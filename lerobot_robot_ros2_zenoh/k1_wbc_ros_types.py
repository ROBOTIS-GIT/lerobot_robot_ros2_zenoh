"""ROS interface definitions for the deployed K1 command controller."""

# Contract source:
# ai_sapiens_public/ai_sapiens/ai_sapiens_bringup/config/k1_rev1/
# k1_rev1_controllers.yaml and the public impedance controller header.
JOINT_IMPEDANCE_COMMAND_TYPE = "ai_sapiens_interfaces/msg/JointImpedanceCommand"
JOINT_IMPEDANCE_COMMAND_DEFINITION = """\
std_msgs/Header header

float64[] positions    # rad
float64[] feedforward  # N*m
float64[] kp           # N*m/rad
float64[] kd           # N*m/(rad/s)
"""

SET_BOOL_TYPE = "std_srvs/srv/SetBool"
SET_BOOL_REQUEST_DEFINITION = "bool data\n"
SET_BOOL_RESPONSE_DEFINITION = "bool success\nstring message\n"

TRIGGER_TYPE = "std_srvs/srv/Trigger"
# A comment represents the valid empty Trigger request while remaining nonempty
# for SDK versions that use blank definitions to mean "auto-load".
TRIGGER_REQUEST_DEFINITION = "# Empty request\n"
TRIGGER_RESPONSE_DEFINITION = "bool success\nstring message\n"


def service_definitions(
    service_type: str,
) -> tuple[str, str]:
    """Return the request and response definitions for a K1 service."""
    if service_type == SET_BOOL_TYPE:
        return (
            SET_BOOL_REQUEST_DEFINITION,
            SET_BOOL_RESPONSE_DEFINITION,
        )
    if service_type == TRIGGER_TYPE:
        return (
            TRIGGER_REQUEST_DEFINITION,
            TRIGGER_RESPONSE_DEFINITION,
        )
    raise ValueError(f"unsupported K1 service type: {service_type}")
