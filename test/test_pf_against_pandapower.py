# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import sys

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_almost_equal as equal

import pypsa
from pypsa.constants import DEFAULT_TIMESTAMP

PANDAS_3 = int(pd.__version__.split(".")[0]) >= 3


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="Test requires Python 3.12 or higher"
)
@pytest.mark.skipif(PANDAS_3, reason="pandapower does not yet support pandas 3")
@pytest.mark.parametrize("use_pandapower_index", [True, False])
@pytest.mark.parametrize("extra_line_data", [True, False])
def test_pandapower_custom_case(
    pandapower_custom_network, use_pandapower_index, extra_line_data
):
    import pandapower as pp

    net = pandapower_custom_network
    # because of phase angles, need to init with DC
    pp.runpp(net, calculate_voltage_angles=True, init="dc")
    n = pypsa.Network()
    n.import_from_pandapower_net(
        net, use_pandapower_index=use_pandapower_index, extra_line_data=extra_line_data
    )

    # seed PF with LPF solution because of phase angle jumps
    n.lpf()
    n.pf(use_seed=True)

    # use same index for everything
    net.res_bus.index = net.bus.name.values
    net.res_line.index = net.line.name.values

    # compare bus angles
    equal(
        n.c.buses.dynamic.v_ang.loc[DEFAULT_TIMESTAMP] * 180 / np.pi,
        net.res_bus.va_degree,
    )

    # compare bus voltage magnitudes
    equal(n.c.buses.dynamic.v_mag_pu.loc[DEFAULT_TIMESTAMP], net.res_bus.vm_pu)

    # pandapower folds shunt impedance power into the bus totals, while PyPSA
    # reports it on the shunt component (p positive if load, q positive if
    # generation), so add it back in the bus injection convention before comparing
    buses_i = n.c.buses.static.index
    shunt = n.c.shunt_impedances
    by_bus = shunt.static.bus
    p_per_shunt = shunt.dynamic.p.loc[DEFAULT_TIMESTAMP]
    q_per_shunt = shunt.dynamic.q.loc[DEFAULT_TIMESTAMP]
    shunt_p = p_per_shunt.groupby(by_bus).sum().reindex(buses_i, fill_value=0.0)
    shunt_q = q_per_shunt.groupby(by_bus).sum().reindex(buses_i, fill_value=0.0)
    bus_p = n.c.buses.dynamic.p.loc[DEFAULT_TIMESTAMP] - shunt_p
    bus_q = n.c.buses.dynamic.q.loc[DEFAULT_TIMESTAMP] + shunt_q

    # compare bus active power (NB: pandapower uses load signs)
    equal(bus_p, -net.res_bus.p_mw)

    # compare bus reactive power (NB: pandapower uses load signs)
    equal(bus_q, -net.res_bus.q_mvar)

    # compare branch flows
    equal(n.c.lines.dynamic.p0.loc[DEFAULT_TIMESTAMP], net.res_line.p_from_mw)
    equal(n.c.lines.dynamic.p1.loc[DEFAULT_TIMESTAMP], net.res_line.p_to_mw)
    equal(n.c.lines.dynamic.q0.loc[DEFAULT_TIMESTAMP], net.res_line.q_from_mvar)
    equal(n.c.lines.dynamic.q1.loc[DEFAULT_TIMESTAMP], net.res_line.q_to_mvar)

    equal(n.c.transformers.dynamic.p0.loc[DEFAULT_TIMESTAMP], net.res_trafo.p_hv_mw)
    equal(n.c.transformers.dynamic.p1.loc[DEFAULT_TIMESTAMP], net.res_trafo.p_lv_mw)
    equal(n.c.transformers.dynamic.q0.loc[DEFAULT_TIMESTAMP], net.res_trafo.q_hv_mvar)
    equal(n.c.transformers.dynamic.q1.loc[DEFAULT_TIMESTAMP], net.res_trafo.q_lv_mvar)


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="Test requires Python 3.12 or higher"
)
@pytest.mark.skipif(PANDAS_3, reason="pandapower does not yet support pandas 3")
@pytest.mark.parametrize(
    ("x02", "s_nom02", "dispatch", "flows", "objective"),
    [
        # Equal reactances: f02 = (100 + p_cheap) / 3, so the 40 MW limit
        # on line 0-2 caps the cheap generator at 20 MW.
        (0.1, 40, [20, 80], [-20, 60, 40], 4200),
        (0.1, 100, [100, 0], [100 / 3, 100 / 3, 200 / 3], 1000),
        # Doubling x02 shifts flow to the indirect path: f02 = (100 +
        # p_cheap) / 4, so the same limit now allows 60 MW of cheap power.
        (0.2, 40, [60, 40], [20, 60, 40], 2600),
    ],
)
def test_pandapower_dc_opf_against_pypsa(x02, s_nom02, dispatch, flows, objective):
    import pandapower as pp

    # Three-bus triangle: cheap generator at bus 0, expensive at bus 1,
    # 100 MW load at bus 2. The loop makes the flow split depend on KVL.
    # Reactances are in p.u. on a 100 MVA base (12.1 ohm at 110 kV).
    lines = [(0, 1, 0.1, 100), (1, 2, 0.1, 100), (0, 2, x02, s_nom02)]

    net = pp.create_empty_network(sn_mva=100)
    buses = [pp.create_bus(net, vn_kv=110) for _ in range(3)]
    cheap = pp.create_gen(
        net, buses[0], p_mw=0, vm_pu=1, min_p_mw=0, max_p_mw=100, slack=True
    )
    expensive = pp.create_gen(net, buses[1], p_mw=0, vm_pu=1, min_p_mw=0, max_p_mw=100)
    pp.create_load(net, buses[2], p_mw=100, q_mvar=0, controllable=False)
    for bus0, bus1, x, s_nom in lines:
        pp.create_line_from_parameters(
            net,
            buses[bus0],
            buses[bus1],
            length_km=1,
            r_ohm_per_km=0,
            x_ohm_per_km=x * 121,
            c_nf_per_km=0,
            max_i_ka=s_nom / (np.sqrt(3) * 110),
            max_loading_percent=100,
        )
    pp.create_poly_cost(net, cheap, "gen", cp1_eur_per_mw=10)
    pp.create_poly_cost(net, expensive, "gen", cp1_eur_per_mw=50)

    pp.rundcopp(net)
    assert net.OPF_converged

    n = pypsa.Network()
    n.add("Bus", ["bus0", "bus1", "bus2"], v_nom=110)
    n.add("Generator", "cheap", bus="bus0", p_nom=100, marginal_cost=10)
    n.add("Generator", "expensive", bus="bus1", p_nom=100, marginal_cost=50)
    n.add("Load", "load", bus="bus2", p_set=100)
    for i, (bus0, bus1, x, s_nom) in enumerate(lines):
        n.add(
            "Line",
            f"line{i}",
            bus0=f"bus{bus0}",
            bus1=f"bus{bus1}",
            x=x * 121,
            s_nom=s_nom,
        )

    status, condition = n.optimize()
    assert (status, condition) == ("ok", "optimal")

    equal(n.c.generators.dynamic.p.loc[DEFAULT_TIMESTAMP], dispatch, decimal=4)
    equal(net.res_gen.p_mw, dispatch, decimal=4)
    equal(n.c.lines.dynamic.p0.loc[DEFAULT_TIMESTAMP], flows, decimal=4)
    equal(net.res_line.p_from_mw, flows, decimal=4)
    assert n.objective == pytest.approx(objective, rel=1e-6)
    assert net.res_cost == pytest.approx(objective, rel=1e-6)

    # Angles are only defined up to a constant; align both at bus 0.
    angles = n.c.buses.dynamic.v_ang.loc[DEFAULT_TIMESTAMP] * 180 / np.pi
    equal(angles - angles.iloc[0], net.res_bus.va_degree, decimal=4)
