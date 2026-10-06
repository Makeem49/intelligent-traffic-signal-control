from __future__ import annotations

import numpy as np

from controllers.rules import (
    FixedTimeController,
    WebsterController,
    SOTLController,
)

from controllers.sac_expert import SACExpert


class ControllerManager:

    CONTROLLER_NAMES = {
        0: "Fixed-Time",
        1: "Webster",
        2: "SOTL",
        3: "SAC Expert",
    }

    def __init__(
        self,
        cfg,
        sac_state_dim,
        device="cpu",
    ):

        controllers_cfg = cfg["controllers"]

        # -----------------------------------------------------
        # Classical controllers
        # -----------------------------------------------------

        self.controllers = {

            0: FixedTimeController(
                cycle=controllers_cfg["fixed"]["cycle"]
            ),

            1: WebsterController(
                min_green=controllers_cfg["webster"]["min_green"],
                max_green=controllers_cfg["webster"]["max_green"],
                lost_time=controllers_cfg["webster"]["lost_time"],
                cycle=controllers_cfg["webster"]["cycle"],
            ),

            2: SOTLController(
                threshold=controllers_cfg["sotl"]["threshold"],
                margin=controllers_cfg["sotl"]["margin"],
                min_green=controllers_cfg["sotl"]["min_green"],
                max_green=controllers_cfg["sotl"]["max_green"],
            ),

            # SAC Expert was trained using the 14-D
            # environment state.
            3: SACExpert(
                state_dim=sac_state_dim,
                device=device,
            ),
        }

    # ---------------------------------------------------------
    # Controller name
    # ---------------------------------------------------------

    def name(self, controller_id):

        controller_id = int(controller_id)

        if controller_id not in self.CONTROLLER_NAMES:
            raise ValueError(
                f"Invalid controller ID: {controller_id}"
            )

        return self.CONTROLLER_NAMES[controller_id]

    # ---------------------------------------------------------
    # Load trained SAC Expert
    # ---------------------------------------------------------

    def load_sac_expert(self, checkpoint):

        self.controllers[3].load(checkpoint)

        print(
            f"SAC Expert loaded -> {checkpoint}"
        )

    # ---------------------------------------------------------
    # Produce target traffic stage
    # ---------------------------------------------------------

    def act(
        self,
        controller_id,
        rule_obs,
        sac_state,
    ):

        controller_id = int(controller_id)

        if controller_id not in self.controllers:
            raise ValueError(
                f"Invalid controller ID: {controller_id}"
            )

        controller = self.controllers[controller_id]

        # Classical controllers
        if controller_id in (0, 1, 2):

            target_stage = controller.act(rule_obs)

        # SAC Expert
        else:

            sac_state = np.asarray(
                sac_state,
                dtype=np.float32
            )

            if sac_state.shape != (14,):
                raise ValueError(
                    f"SAC Expert expects a 14-D state, "
                    f"got shape {sac_state.shape}"
                )

            target_stage = controller.act(
                sac_state
            )

        # -----------------------------------------------------
        # Validate output
        # -----------------------------------------------------

        if target_stage not in (0, 1):

            raise ValueError(
                f"Controller {controller_id} returned "
                f"invalid stage: {target_stage}"
            )

        return int(target_stage)