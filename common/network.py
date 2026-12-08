"""Access points (ceiling, facing down) and tag antennas."""
import numpy as np


def ap_positions(cfg):
    r = cfg["radio"]
    return [(float(x), float(y), float(r["ap_height_m"])) for y in r["ap_grid"]["y"] for x in r["ap_grid"]["x"]]


def add_aps(scene, cfg, indices=None, as_rx=False):
    """APs as transmitters (default; reciprocity: tag uplink = AP downlink channel) facing straight down."""
    import sionna.rt as rt
    r = cfg["radio"]
    scene.tx_array = rt.PlanarArray(num_rows=r["ap_array"]["rows"], num_cols=r["ap_array"]["cols"],
                                    vertical_spacing=0.5, horizontal_spacing=0.5,
                                    pattern=r["ap_array"]["pattern"], polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    for t in list(scene.transmitters):
        scene.remove(t)
    pos = ap_positions(cfg)
    idx = range(len(pos)) if indices is None else indices
    for i in idx:
        # orientation [yaw, pitch, roll]; pitch +90 deg turns the +x boresight straight down
        scene.add(rt.Transmitter(name=f"ap{i}", position=list(pos[i]), orientation=[0.0, float(np.pi / 2), 0.0],
                                 power_dbm=float(r["tx_power_dbm"])))
    return [pos[i] for i in idx]


def noise_dbm(cfg):
    r = cfg["radio"]
    return -174 + 10 * np.log10(r["bandwidth_hz"]) + r["noise_figure_db"]
