"""Generate the self-contained four-arm SUMO test network."""

from pathlib import Path
import argparse
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
NET = ROOT / "network"
NET.mkdir(exist_ok=True)


# ============================================================
# SCENARIOS
# ============================================================

SCENARIOS = {
    "balanced": {
        "north": 360,
        "south": 360,
        "east": 240,
        "west": 240,
    },

    "ns_heavy": {
        "north": 600,
        "south": 600,
        "east": 150,
        "west": 150,
    },

    "ew_heavy": {
        "north": 150,
        "south": 150,
        "east": 600,
        "west": 600,
    },

    "asymmetric": {
        "north": 600,
        "south": 200,
        "east": 500,
        "west": 100,
    },
}


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Generate SUMO traffic network for a selected scenario."
)

parser.add_argument(
    "--scenario",
    choices=SCENARIOS.keys(),
    default="balanced",
    help="Traffic demand scenario.",
)

args = parser.parse_args()

scenario_name = args.scenario
demand = SCENARIOS[scenario_name]


# ============================================================
# NETWORK NODES
# ============================================================

nodes = '''<?xml version="1.0" encoding="UTF-8"?>
<nodes>
    <node id="intersection" x="0" y="0" type="traffic_light"/>
    <node id="north" x="0" y="500"/>
    <node id="south" x="0" y="-500"/>
    <node id="east" x="500" y="0"/>
    <node id="west" x="-500" y="0"/>
</nodes>
'''


# ============================================================
# NETWORK EDGES
# ============================================================

edges = '''<?xml version="1.0" encoding="UTF-8"?>
<edges>
    <edge id="north_in"
          from="north"
          to="intersection"
          numLanes="1"
          speed="13.89"/>

    <edge id="south_in"
          from="south"
          to="intersection"
          numLanes="1"
          speed="13.89"/>

    <edge id="east_in"
          from="east"
          to="intersection"
          numLanes="1"
          speed="13.89"/>

    <edge id="west_in"
          from="west"
          to="intersection"
          numLanes="1"
          speed="13.89"/>

    <edge id="north_out"
          from="intersection"
          to="north"
          numLanes="1"
          speed="13.89"/>

    <edge id="south_out"
          from="intersection"
          to="south"
          numLanes="1"
          speed="13.89"/>

    <edge id="east_out"
          from="intersection"
          to="east"
          numLanes="1"
          speed="13.89"/>

    <edge id="west_out"
          from="intersection"
          to="west"
          numLanes="1"
          speed="13.89"/>
</edges>
'''


# ============================================================
# ROUTES + TRAFFIC FLOWS
# ============================================================

routes = f'''<?xml version="1.0" encoding="UTF-8"?>
<routes>

    <vType
        id="car"
        accel="2.6"
        decel="4.5"
        sigma="0.5"
        length="5"
        minGap="2.5"
        maxSpeed="13.89"/>

    <route
        id="r_ns"
        edges="north_in south_out"/>

    <route
        id="r_sn"
        edges="south_in north_out"/>

    <route
        id="r_ew"
        edges="east_in west_out"/>

    <route
        id="r_we"
        edges="west_in east_out"/>


    <flow
        id="north_flow"
        type="car"
        route="r_ns"
        begin="0"
        end="900"
        vehsPerHour="{demand["north"]}"
        departLane="best"
        departSpeed="max"/>

    <flow
        id="south_flow"
        type="car"
        route="r_sn"
        begin="0"
        end="900"
        vehsPerHour="{demand["south"]}"
        departLane="best"
        departSpeed="max"/>

    <flow
        id="east_flow"
        type="car"
        route="r_ew"
        begin="0"
        end="900"
        vehsPerHour="{demand["east"]}"
        departLane="best"
        departSpeed="max"/>

    <flow
        id="west_flow"
        type="car"
        route="r_we"
        begin="0"
        end="900"
        vehsPerHour="{demand["west"]}"
        departLane="best"
        departSpeed="max"/>

</routes>
'''


# ============================================================
# WRITE XML FILES
# ============================================================

(NET / "nodes.nod.xml").write_text(nodes)
(NET / "edges.edg.xml").write_text(edges)
(NET / "routes.rou.xml").write_text(routes)


# ============================================================
# FIND NETCONVERT
# ============================================================

netconvert = shutil.which("netconvert")

if not netconvert:
    raise SystemExit(
        "netconvert not found. Set SUMO_HOME/PATH first."
    )


# ============================================================
# BUILD SUMO NETWORK
# ============================================================

subprocess.run(
    [
        netconvert,
        "--node-files",
        str(NET / "nodes.nod.xml"),
        "--edge-files",
        str(NET / "edges.edg.xml"),
        "--tls.guess",
        "true",
        "--tls.default-type",
        "static",
        "--tls.green.time",
        "30",
        "--tls.yellow.time",
        "3",
        "--tls.red.time",
        "0",
        "--output-file",
        str(NET / "network.net.xml"),
    ],
    check=True,
)


# ============================================================
# COPY ROUTE FILE
# ============================================================

shutil.copy2(
    NET / "routes.rou.xml",
    NET / "network.rou.xml",
)


# ============================================================
# REPORT
# ============================================================

print("=" * 60)
print("SUMO NETWORK GENERATION COMPLETE")
print("=" * 60)

print(f"Scenario: {scenario_name}")
print()

print("Traffic demand:")
print(f"  North -> South : {demand['north']} veh/h")
print(f"  South -> North : {demand['south']} veh/h")
print(f"  East  -> West  : {demand['east']} veh/h")
print(f"  West  -> East  : {demand['west']} veh/h")

print()
print("Generated files:")

for p in [
    "nodes.nod.xml",
    "edges.edg.xml",
    "network.net.xml",
    "network.rou.xml",
]:
    print(f"{p:20s}: {NET / p}")

print()
print("Network: one four-arm signalised intersection")
print("=" * 60)