"""Motor models the playground can put in the robot besides the XL330 (see servos/README.md).

Both HD-1910 fits are plain P control with a duty limit and no current limit. LuwuDynamics' file names the STS3215
controller with its speed limit switched off, which is the same law.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent / "servos"
XL330_KG, HD1910_KG = 0.018, 0.021
# name -> file, duty cycle per rad of error and unit of firmware P
HD1910 = {"hd1910-feetech": ("hd1910-feetech.json", 0.163), "hd1910-luwu": ("hd1910-luwu.json", None)}
NAMES = ("xl330", *HD1910)


def load(name: str, vin: float, kp: float | None, like=None):
    """BAM model of an HD-1910. kp None: the whole number at which it is as stiff as `like` (the trained motor)."""
    from bam.actuator import VoltageControlledActuator
    from bam.model import models
    from bam.parameter import Parameter
    from bam.testbench import Pendulum

    file, gain = HD1910[name]
    data = json.loads((HERE / file).read_text())
    gain = gain or 0.166 * data["error_gain_ratio"]

    class HD1910Actuator(VoltageControlledActuator):
        def __init__(self):
            super().__init__(Pendulum, vin=vin, kp=5.0, error_gain=gain, max_pwm=0.97)

        def initialize(self):
            self.model.kt, self.model.R = Parameter(0.6, 0.1, 2.0), Parameter(4.0, 1.0, 10.0)
            self.model.armature = Parameter(0.0018, 0.0001, 0.01)

        def get_extra_inertia(self):
            return self.model.armature.value

    model = models["m6"]()
    model.set_actuator(HD1910Actuator())
    missing = [k for k in model.get_parameters() if k not in data]
    assert not missing, missing
    model.load_parameters_from_dict(data)
    model.actuator.kp = kp or max(1, round(stiffness(like) / (stiffness(model) / 5.0)))
    return model


def stiffness(m) -> float:
    """Motor torque per rad of position error, before the duty limit (N.m/rad)."""
    a = m.actuator
    return a.kp * a.error_gain * a.vin * m.kt.value / m.R.value


def stall(m) -> float:
    a = m.actuator
    amps = a.max_pwm * a.vin / m.R.value
    return m.kt.value * (min(amps, a.max_current) if a.max_current else amps)
