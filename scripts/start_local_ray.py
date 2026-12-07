"""Forward the configured dashboard-agent port to the Ray 2.59 raylet."""
import sys

from ray import __version__
from ray._private import ray_constants, services
from ray.scripts.scripts import main


def run():
    agent_port = next(
        (option.partition("=")[2] for option in sys.argv
         if option.startswith("--dashboard-agent-listen-port=")), ""
    )
    if __version__ == "2.59.0" and agent_port:
        start_process = services.start_ray_process

        def start_with_agent_port(command, process_type, *args, **kwargs):
            if process_type == ray_constants.PROCESS_TYPE_RAYLET and not any(
                argument.startswith("--dashboard_agent_listen_port=") for argument in command
            ):
                command = [*command, f"--dashboard_agent_listen_port={agent_port}"]
            return start_process(command, process_type, *args, **kwargs)

        services.start_ray_process = start_with_agent_port
    main()


if __name__ == "__main__":
    run()
