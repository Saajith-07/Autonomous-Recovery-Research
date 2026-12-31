import os
import sys
import importlib
import traceback

modules = """
numpy scipy sklearn pandas matplotlib cv2
torch torchvision PIL carla py_trees networkx
shapely psutil xmlschema ephem tabulate pygame
dictor requests simplejson yaml zmq lxml
ruamel.yaml textx nltk nvidia_smi
pytorch_lightning tensorboard wandb imageio
skimage imgaug reliability
""".split()

failures = []

print("===== RUNTIME IMPORT VERIFICATION =====")

for name in modules:
    try:
        module = importlib.import_module(name)
        print(name, getattr(module, "__version__", "N/A"), "PASS")
    except Exception as error:
        failures.append(name)
        print(name, "FAIL", repr(error))

print("Imports passed:", len(modules) - len(failures), "/", len(modules))

if failures:
    print("Failed imports:", failures)
    sys.exit(1)

import numpy as np
import scipy
import cv2
import torch
import torchvision
import PIL
import carla
import py_trees
import networkx as nx
import zmq
import pytorch_lightning as pl
import imgaug.augmenters as iaa

from shapely.geometry import Point
from reliability.Distributions import Weibull_Distribution

print("\n===== PROTECTED CORE VERSIONS =====")

assert torch.__version__ == "1.7.1+cu110"
assert torchvision.__version__ == "0.8.2+cu110"
assert np.__version__ == "1.21.6"
assert PIL.__version__ == "7.0.0"
assert scipy.__version__ == "1.7.3"
assert cv2.__version__ == "4.5.5"
assert torch.cuda.is_available()

print("Core version verification: PASS")

print("\n===== NETWORKX =====")

graph = nx.DiGraph()
graph.add_edge("A", "B", weight=1)
graph.add_edge("B", "C", weight=2)

assert nx.shortest_path(graph, "A", "C") == ["A", "B", "C"]

print("Graph operations: PASS")

print("\n===== SHAPELY =====")

assert Point(0, 0).distance(Point(3, 4)) == 5.0

print("Geometry operations: PASS")

print("\n===== BEHAVIOUR TREE =====")

node = py_trees.behaviours.Success(name="Verification")
node.tick_once()

assert node.status == py_trees.common.Status.SUCCESS

print("Behaviour tree: PASS")

print("\n===== RELIABILITY DISTRIBUTION =====")

distribution = Weibull_Distribution(alpha=10, beta=2)

survival = distribution.SF(
    xvals=np.array([1., 5., 10.]),
    show_plot=False
)

assert np.isfinite(survival).all()
assert np.all(np.diff(survival) <= 0)

print("Weibull survival:", survival)
print("Reliability distribution: PASS")

print("\n===== IMAGE AUGMENTATION =====")

image = np.zeros((32, 32, 3), dtype=np.uint8)
image[:, :16] = 255

augmented = iaa.Fliplr(1.0).augment_image(image)

assert np.array_equal(augmented, image[:, ::-1])

print("Image augmentation: PASS")

print("\n===== ZEROMQ =====")

context = zmq.Context()
sender = context.socket(zmq.PAIR)
receiver = context.socket(zmq.PAIR)

sender.setsockopt(zmq.LINGER, 0)
receiver.setsockopt(zmq.LINGER, 0)
sender.setsockopt(zmq.SNDTIMEO, 2000)
receiver.setsockopt(zmq.RCVTIMEO, 2000)

try:
    sender.bind("inproc://verification")
    receiver.connect("inproc://verification")
    sender.send_string("simplex")
    assert receiver.recv_string() == "simplex"
finally:
    sender.close()
    receiver.close()
    context.term()

print("ZeroMQ communication: PASS")

print("\n===== PYTORCH LIGHTNING =====")

class TestModel(pl.LightningModule):
    def __init__(self):
        super(TestModel, self).__init__()
        self.layer = torch.nn.Linear(3, 2)

    def forward(self, x):
        return self.layer(x)

model = TestModel().cuda().eval()

with torch.no_grad():
    output = model(torch.ones(4, 3, device="cuda"))

assert output.shape == (4, 2)
assert torch.isfinite(output).all().item()

print("Lightning GPU inference: PASS")

print("\n===== CARLA CONNECTION =====")

client = carla.Client(
    os.environ["WIN_HOST"],
    int(os.environ["CARLA_PORT"])
)

client.set_timeout(20.0)

client_version = client.get_client_version()
server_version = client.get_server_version()

print("Client version:", client_version)
print("Server version:", server_version)

assert client_version == server_version == "0.9.10"

world = client.get_world()

print("Map:", world.get_map().name)
print("Available maps:", client.get_available_maps())
print("Spawn points:", len(world.get_map().get_spawn_points()))

library = world.get_blueprint_library()

for sensor in [
    "sensor.camera.rgb",
    "sensor.lidar.ray_cast",
    "sensor.other.radar"
]:
    assert library.find(sensor) is not None
    print(sensor, "PASS")

print("CARLA connection: PASS")

print("\n===== BASELINE MODULE IMPORTS =====")

baseline_modules = [
    "agents.navigation.local_planner",
    "srunner.scenariomanager.carla_data_provider",
    "srunner.scenariomanager.timer",
    "leaderboard.autoagents.autonomous_agent",
    "leaderboard.envs.sensor_interface",
    "leaderboard.utils.route_parser",
    "controller.dm",
    "controller.Controller_Selector",
    "introspection.Introspective_LSTM",
    "carla_project.src.image_model"
]

for name in baseline_modules:
    try:
        importlib.import_module(name)
        print(name, "PASS")
    except Exception:
        failures.append(name)
        print(name, "FAIL")
        traceback.print_exc()

print("Baseline imports passed:",
      len(baseline_modules) - len(failures),
      "/", len(baseline_modules))

if failures:
    print("Failed modules:", failures)
    sys.exit(1)

print("ALL SELECTED RUNTIME TESTS PASSED")
