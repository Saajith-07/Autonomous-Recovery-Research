import os
import sys
import carla

host = os.environ.get("WIN_HOST")

if not host:
    sys.exit("WIN_HOST environment variable is missing")

port = 2000

print("===== CARLA CONNECTION VERIFICATION =====")
print("Host:", host)
print("Port:", port)

try:
    client = carla.Client(host, port)
    client.set_timeout(20.0)

    client_version = client.get_client_version()
    server_version = client.get_server_version()

    print("\n===== VERSION VERIFICATION =====")
    print("Client version:", client_version)
    print("Server version:", server_version)

    if client_version != server_version:
        raise RuntimeError("Client/server version mismatch")

    print("[PASS] Client and server versions match")

    world = client.get_world()
    current_map = world.get_map()
    available_maps = client.get_available_maps()
    spawn_points = current_map.get_spawn_points()

    print("\n===== SIMULATION INFORMATION =====")
    print("Current map:", current_map.name)
    print("Available maps:", len(available_maps))

    for map_name in available_maps:
        print(" -", map_name)

    print("Spawn points:", len(spawn_points))

    snapshot = world.get_snapshot()

    print("Simulation frame:", snapshot.frame)
    print("Simulation time:", snapshot.timestamp.elapsed_seconds)

    print("\n===== SENSOR BLUEPRINTS =====")

    library = world.get_blueprint_library()

    sensors = [
        "sensor.camera.rgb",
        "sensor.lidar.ray_cast",
        "sensor.other.radar"
    ]

    for sensor in sensors:
        library.find(sensor)
        print("[PASS]", sensor)

    print("\n===== FINAL RESULT =====")
    print("CARLA CONNECTION TEST PASSED")

except Exception as e:
    print("\n[FAIL]", type(e).__name__, str(e))
    sys.exit(1)
