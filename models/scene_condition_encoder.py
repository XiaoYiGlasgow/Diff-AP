"""
 scenes conditions encoder - For Diffusion Hazard scene generation

 Encoding Generating Conditions:
1.  Historical scene characteristics (from GNN+Trans encoder It’s...384 V-output)
2. SVO Angle conditions (control of behavioural tendencies))
3. Danger Target (target hazard level))

 Output:256 Weight vector, for guidance Diffusion Generate
"""

import os
import sys

# A nuplan-devkit source checkout contains a wheel-cache directory `torch/` at its
# root, which shadows the real PyTorch when the checkout is on sys.path. Drop such
# entries for the duration of the torch import only, then restore sys.path --
# removing them permanently would make `import nuplan` fail for everything
# imported afterwards.
_saved_sys_path = list(sys.path)
sys.path = [
    p for p in sys.path
    if os.path.basename(os.path.normpath(p)) != "nuplan-devkit"
]
try:
    import torch
finally:
    sys.path = _saved_sys_path
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from dataclasses import dataclass


@dataclass
class ConditionEncoderConfig:
    """ Condition Encoder Configuration"""
    scene_feat_dim: int = 384   # GNN+Trans encoder Output dimension
    condition_dim: int = 256    #  Conditional vector dimension
    svo_embed_dim: int = 64     # SVO Embedded dimensions
    danger_embed_dim: int = 64  # Danger Embedded dimensions
    agent_state_embed_dim: int = 32  # Key agent kinematic state embed dim
    # B1(v9  Phase 2):condition  Accession or not key agent It’s... xy  Location(ego-centric).
    # False =  Phase 1  Behaviour (use only) heading,vx,vy → 4 V-Demex);True =  Add xy(→ 6 V-Demex).
    use_agent_xy: bool = False
    # B1 Quantification Amendment:agent xy(ego-centric) The original mass is tens of metres.(|x| Middle~26/max~74), Much greater than
    # heading[-1,1]/vx Number of places;forward - Yes. xy  Saved by scale  Normalize to the same level, avoid dominance/ Interference condition.
    #  Attention.:train with eval It has to be the same. scale( Default is the same; changes are made on both sides).
    agent_xy_scale: float = 30.0
    svo_center_deg: float = 45.0
    svo_half_range_deg: float = 90.0
    danger_scale: float = 10.0      # tent  Function Approximate 6~8, Use 10  Jean. [0,1]  Scope fully utilized
    danger_gap_scale: float = 2.0   # pred_danger + 0.5 It’s... gap  About 0.5~2,scale=2  Normalization makes sense.
    # B1(v10 CFG): Properties classifier-free guidance  Switches.
    # Phase 0  Medical examination certificate v9 It’s... danger  Conditional ignored(conditioning collapse);To let danger Be a controlled spin button,
    # You have to do it at random. danger  Replace the weight with the studyable null token( Properties dropout), Forced model learned cond/uncond That’s different.,
    # In the reasoning CFG Zoom in..True  Create null_danger_embed / null_danger_gap_embed  Parameters.
    # 【 Default Backcompatibility False → No new arguments, old v9 checkpoint  Still. strict load.v10  Training requirements True.
    danger_dropout_enable: bool = False


class SceneConditionEncoder(nn.Module):
    """
     scenes conditions encoder

    & Use the scene feature, SVO Angle and Danger Targets are integrated into a uniform condition vector,
    For guidance Diffusion Models generate more dangerous trajectories.

     Input:
    - scene_feat: [batch, 384]  From GNN+Trans encoder The scene characteristics of the
    - svo_angle: [batch, 1] SVO Angle (degrees), range[-45°, 135°]
      -  Competition(-45°) →  Generate more dangerous trajectories
      -  Cooperative(45°) →  Generate safer tracks
    - inherent_danger: [batch, 1]  Risk index for historical trajectory (inherent risk in scenes))
    - danger_target: [batch, 1]  Target hazard level (should) > inherent_danger)

     Output:
    - condition: [batch, 256]  Condition vector
    """

    def __init__(self, config: ConditionEncoderConfig = None):
        super().__init__()

        if config is None:
            config = ConditionEncoderConfig()

        self.config = config

        #  History scene encoding
        self.scene_encoder = nn.Sequential(
            nn.Linear(config.scene_feat_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, config.condition_dim)
        )

        # SVO Angle Encoding
        #  Input: Angle value (degrees), to[-1, 1]
        self.svo_encoder = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, config.svo_embed_dim),
            nn.LayerNorm(config.svo_embed_dim)
        )

        # Danger Destination Encoding
        #  Input:[inherent_danger, danger_target]  Two values
        self.danger_encoder = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, config.danger_embed_dim),
            nn.LayerNorm(config.danger_embed_dim)
        )

        # Danger gap Encoding (optional, to emphasize over-the-horizon))
        self.danger_gap_encoder = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )

        # Key agent kinematic state encoder
        # use_agent_xy=False: [sin(heading), cos(heading), vx, vy] = 4-dim( Phase 1)
        # use_agent_xy=True : [x, y, sin(heading), cos(heading), vx, vy] = 6-dim（B1）
        self.use_agent_xy = config.use_agent_xy
        self.agent_xy_scale = config.agent_xy_scale
        self._agent_state_in_dim = 6 if config.use_agent_xy else 4
        self.agent_state_encoder = nn.Sequential(
            nn.Linear(self._agent_state_in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, config.agent_state_embed_dim),
            nn.LayerNorm(config.agent_state_embed_dim)
        )

        #  Conditional Integration Layer: scene(256) + svo(64) + danger(64) + agent_state(32) = 416
        fusion_input_dim = (config.condition_dim + config.svo_embed_dim
                            + config.danger_embed_dim + config.agent_state_embed_dim)
        self.condition_fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, config.condition_dim)
        )

        #  Output Layer (optional enhancements))
        self.output_enhance = nn.Sequential(
            nn.LayerNorm(config.condition_dim),
            nn.Linear(config.condition_dim, config.condition_dim)
        )

        # B1(v10 CFG): Learning null-danger token, Properties dropout  Replace danger  Scale.
        #  Only danger_dropout_enable  Created from time to time, guaranteed old checkpoint  Backward Compatibility (no new introduced) key).
        self.danger_dropout_enable = config.danger_dropout_enable
        if config.danger_dropout_enable:
            #  Replace danger_embed(64 V) and danger_gap_embed(32 V);[1, dim]  Easy. broadcast.
            self.null_danger_embed = nn.Parameter(torch.zeros(1, config.danger_embed_dim))
            self.null_danger_gap_embed = nn.Parameter(torch.zeros(1, 32))
            nn.init.normal_(self.null_danger_embed, std=0.02)
            nn.init.normal_(self.null_danger_gap_embed, std=0.02)

        print("[SceneConditionEncoder] initialised")
        print(f"  - Scene feat dim: {config.scene_feat_dim}")
        print(f"  - Condition dim: {config.condition_dim}")
        print(f"  - SVO embed dim: {config.svo_embed_dim}")
        print(f"  - Danger embed dim: {config.danger_embed_dim}")
        print(f"  - Agent state embed dim: {config.agent_state_embed_dim}")

    def forward(
        self,
        scene_feat: torch.Tensor,
        svo_angle: torch.Tensor,
        inherent_danger: torch.Tensor,
        danger_target: torch.Tensor,
        agent_state: Optional[torch.Tensor] = None,
        danger_dropout: float = 0.0,
        force_null_danger: bool = False,
    ) -> torch.Tensor:
        """
         Encoding Generating Conditions

        Args:
            scene_feat: [batch, 384]  scene characteristics
            svo_angle: [batch, 1] SVO Angle (degrees))
            inherent_danger: [batch, 1]  Historical risk index
            danger_target: [batch, 1]  Target risk index
            agent_state: key agent last-step state in ego-centric frame.
                         use_agent_xy=False → [batch, 3] (heading, vx, vy)；
                         use_agent_xy=True  → [batch, 5] (x, y, heading, vx, vy)。
                         If None, zeros are used (backward-compatible with old checkpoints).
            danger_dropout:  When you’re training, you’re going to do it on a test basis. danger  Replace the weight with the studyable null token
                         ( Properties CFG dropout). Only danger_dropout_enable=True  Entry into force.
            force_null_danger: True  Force full time batch  Use null danger(Inference CFG It’s... uncond  Road).

        Returns:
            [batch, 256]  Condition vector
        """
        batch_size = scene_feat.size(0)

        # B1(v10 CFG): Decision on which samples to use null danger( Properties dropout).
        #   force_null_danger →  All null(Inference uncond  Road);
        #   training & danger_dropout>0 →  Sample by Sample Bernoulli(danger_dropout).
        drop_mask = None
        if self.danger_dropout_enable:
            if force_null_danger:
                drop_mask = torch.ones(batch_size, 1, dtype=torch.bool, device=scene_feat.device)
            elif self.training and danger_dropout > 0.0:
                drop_mask = (torch.rand(batch_size, 1, device=scene_feat.device) < danger_dropout)

        # 1.  scene feature encoding
        scene_embed = self.scene_encoder(scene_feat)  # [batch, 256]

        # 2. SVO Angle Encoding
        svo_normalized = self._normalize_svo(svo_angle)
        svo_embed = self.svo_encoder(svo_normalized)  # [batch, 64]

        # 3. Danger Encoding
        danger_input = self._build_danger_input(inherent_danger, danger_target)  # [batch, 2]
        danger_embed = self.danger_encoder(danger_input)  # [batch, 64]
        if drop_mask is not None:
            danger_embed = torch.where(
                drop_mask, self.null_danger_embed.expand_as(danger_embed), danger_embed)

        # 4. Key agent kinematic state encoding
        # Encode heading as (sin, cos) to avoid discontinuity at ±π
        if agent_state is not None:
            if self.use_agent_xy:
                # agent_state: [batch, 5] = (x, y, heading, vx, vy)
                # B1 Quantification Amendment:xy  Normalize to the same level as other features (see agent_xy_scale)
                xy      = agent_state[:, 0:2] / self.agent_xy_scale  # [batch, 2]
                heading = agent_state[:, 2:3]          # [batch, 1]
                vx      = agent_state[:, 3:4]          # [batch, 1]
                vy      = agent_state[:, 4:5]          # [batch, 1]
                agent_state_input = torch.cat(
                    [xy, torch.sin(heading), torch.cos(heading), vx, vy], dim=-1
                )  # [batch, 6]
            else:
                # agent_state: [batch, 3] = (heading, vx, vy)
                heading = agent_state[:, 0:1]          # [batch, 1]
                vx      = agent_state[:, 1:2]          # [batch, 1]
                vy      = agent_state[:, 2:3]          # [batch, 1]
                agent_state_input = torch.cat(
                    [torch.sin(heading), torch.cos(heading), vx, vy], dim=-1
                )  # [batch, 4]
        else:
            agent_state_input = torch.zeros(
                batch_size, self._agent_state_in_dim, device=scene_feat.device)
        agent_state_embed = self.agent_state_encoder(agent_state_input)  # [batch, 32]

        # 5. Danger gap Encoding (overstepping))
        danger_gap = danger_target - inherent_danger  # [batch, 1]
        danger_gap_normalized = torch.clamp(danger_gap / self.config.danger_gap_scale, 0, 1)
        danger_gap_embed = self.danger_gap_encoder(danger_gap_normalized)  # [batch, 32]
        if drop_mask is not None:
            danger_gap_embed = torch.where(
                drop_mask, self.null_danger_gap_embed.expand_as(danger_gap_embed), danger_gap_embed)

        # 6.  Integration of all conditions: scene(256) + svo(64) + danger(64) + agent_state(32) = 416
        combined = torch.cat([scene_embed, svo_embed, danger_embed, agent_state_embed], dim=-1)
        condition = self.condition_fusion(combined)  # [batch, 256]

        # 7.  Enhanced output: Injection danger gap Information
        condition = condition + 0.3 * F.pad(danger_gap_embed, (0, 256 - 32))
        condition = self.output_enhance(condition)

        return condition

    def encode_svo_only(self, svo_angle: torch.Tensor) -> torch.Tensor:
        """
         Encoding Only SVO Angle (for adjustments in reasoning))

        Args:
            svo_angle: [batch, 1] SVO Angle

        Returns:
            [batch, 64] SVO Embedded
        """
        svo_normalized = self._normalize_svo(svo_angle)
        return self.svo_encoder(svo_normalized)

    def encode_danger_only(self, inherent_danger: torch.Tensor, danger_target: torch.Tensor) -> torch.Tensor:
        """
         Encoding Only Danger Conditions

        Args:
            inherent_danger: [batch, 1]
            danger_target: [batch, 1]

        Returns:
            [batch, 64] Danger Embedded
        """
        danger_input = self._build_danger_input(inherent_danger, danger_target)
        return self.danger_encoder(danger_input)

    def _normalize_svo(self, svo_angle: torch.Tensor) -> torch.Tensor:
        """Normalize SVO angle from degrees into [-1, 1]."""
        normalized = (svo_angle - self.config.svo_center_deg) / self.config.svo_half_range_deg
        return torch.clamp(normalized, -1, 1)

    def _build_danger_input(
        self,
        inherent_danger: torch.Tensor,
        danger_target: torch.Tensor
    ) -> torch.Tensor:
        """Build the 2D danger input expected by the danger encoder."""
        inherent_normalized = torch.clamp(inherent_danger / self.config.danger_scale, 0, 1)
        target_normalized = torch.clamp(danger_target / self.config.danger_scale, 0, 1)
        return torch.cat([inherent_normalized, target_normalized], dim=-1)


class SimpleSceneEncoder(nn.Module):
    """
     Simplified scene encoder

     When?GNN+Trans encoder When features are not available, extract them directly from historical tracks.
    For rapid experiments or independent training Diffusion Model.
    """

    def __init__(
        self,
        ego_history_dim: int = 5,
        agent_history_dim: int = 5,
        output_dim: int = 384,
        history_length: int = 20
    ):
        super().__init__()

        self.ego_history_dim = ego_history_dim
        self.agent_history_dim = agent_history_dim
        self.output_dim = output_dim
        self.history_length = history_length

        self.ego_encoder = nn.Sequential(
            nn.Linear(ego_history_dim * history_length, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 192)
        )

        self.agent_encoder = nn.Sequential(
            nn.Linear(agent_history_dim * history_length, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 192)
        )

        self.relative_encoder = nn.Sequential(
            nn.Linear(history_length, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )

        #  Total dimensions:ego(192) + agent(192) + relative(32) = 416 -> 384
        self.fusion = nn.Linear(416, output_dim)

        print("[SimpleSceneEncoder] initialised")
        print(f"  - Output dim: {output_dim}")

    def forward(
        self,
        ego_history: torch.Tensor,
        agent_history: torch.Tensor
    ) -> torch.Tensor:
        """
         Extract scene characteristics from historical trajectory

        Args:
            ego_history: [batch, T_hist, 5]
            agent_history: [batch, T_hist, 5]

        Returns:
            [batch, 384]  scene characteristics
        """
        batch_size = ego_history.size(0)
        T = ego_history.size(1)

        #  Process historical tracks of different lengths
        #  If the length is greater history_length, Take the last history_length Frame
        #  If the length is less than history_length,padding Present.history_length
        if T > self.history_length:
            ego_history = ego_history[:, -self.history_length:]
            agent_history = agent_history[:, -self.history_length:]
            T = self.history_length
        elif T < self.history_length:
            # Padding Present.history_length
            ego_padding = torch.zeros(batch_size, self.history_length - T, ego_history.size(2),
                                      device=ego_history.device, dtype=ego_history.dtype)
            agent_padding = torch.zeros(batch_size, self.history_length - T, agent_history.size(2),
                                        device=agent_history.device, dtype=agent_history.dtype)
            ego_history = torch.cat([ego_padding, ego_history], dim=1)
            agent_history = torch.cat([agent_padding, agent_history], dim=1)
            T = self.history_length

        # Flatten Historical Trails
        ego_flat = ego_history.view(batch_size, -1)  # [batch, history_length*5]
        agent_flat = agent_history.view(batch_size, -1)  # [batch, history_length*5]

        #  Encoding
        ego_feat = self.ego_encoder(ego_flat)  # [batch, 192]
        agent_feat = self.agent_encoder(agent_flat)  # [batch, 192]

        #  Relative distance characteristics
        distances = torch.norm(ego_history[:, :, :2] - agent_history[:, :, :2], dim=-1)  # [batch, history_length]
        relative_feat = self.relative_encoder(distances)  # [batch, 32]

        #  Integration
        combined = torch.cat([ego_feat, agent_feat, relative_feat], dim=-1)  # [batch, 416]
        scene_feat = self.fusion(combined)  # [batch, 384]

        return scene_feat


class AgentPredictionHead(nn.Module):
    """Predicts key agent baseline trajectory from scene features + agent last state.

    ego trajectory is predicted by GNN+Trans output_head (pre-trained, reused directly).
    This head only predicts the key agent part, conditioned on its last observed state.

    Input:  scene_feat [batch, 384] + agent_last_state [batch, 5]  -> [batch, 389]
    Output: agent_traj [batch, 120]  (Δx/Δy increments for 60 steps)
    """

    def __init__(self, scene_feat_dim: int = 384, agent_state_dim: int = 5, traj_dim: int = 120):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(scene_feat_dim + agent_state_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, traj_dim),
        )

    def forward(self, scene_feat: torch.Tensor, agent_last_state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            scene_feat:       [batch, 384]
            agent_last_state: [batch, 5]  (x, y, heading, vx, vy)
        Returns:
            [batch, 120] agent baseline trajectory increments (Δx/Δy, 60 steps)
        """
        x = torch.cat([scene_feat, agent_last_state], dim=-1)  # [batch, 389]
        return self.head(x)


class MultiAgentConditionEncoder(nn.Module):
    """
     More Agent Condition Encoder

     When there are many things that are important agent, encode all agent Conditions.
     Used to generate multiple involved agent The danger scene..
    """

    def __init__(
        self,
        config: ConditionEncoderConfig = None,
        max_agents: int = 5
    ):
        super().__init__()

        if config is None:
            config = ConditionEncoderConfig()

        self.max_agents = max_agents

        #  Single agent Condition Encoder
        self.single_encoder = SceneConditionEncoder(config)

        #  More agent Integration Layer
        #  Input:max_agents * condition_dim
        self.multi_fusion = nn.Sequential(
            nn.Linear(max_agents * config.condition_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, config.condition_dim)
        )

        # Attention Weight calculation (select the most important agent)
        self.attention = nn.Sequential(
            nn.Linear(config.condition_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        print("[MultiAgentConditionEncoder] initialised")
        print(f"  - Max agents: {max_agents}")

    def forward(
        self,
        scene_feat: torch.Tensor,
        svo_angles: torch.Tensor,
        inherent_dangers: torch.Tensor,
        danger_targets: torch.Tensor,
        agent_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
         Encoding Multiple agent Conditions

        Args:
            scene_feat: [batch, 384]  scene characteristics
            svo_angles: [batch, num_agents, 1] SVO Angle
            inherent_dangers: [batch, num_agents, 1]  Historical risk index
            danger_targets: [batch, num_agents, 1]  Target risk index
            agent_mask: [batch, num_agents]  Valid.agent Mask

        Returns:
            [batch, 256]  Integration Conditional Vector
        """
        batch_size = scene_feat.size(0)
        num_agents = svo_angles.size(1)
        device = scene_feat.device

        #  Encoding Every agent Conditions
        agent_conditions = []
        for i in range(num_agents):
            condition_i = self.single_encoder(
                scene_feat,
                svo_angles[:, i],
                inherent_dangers[:, i],
                danger_targets[:, i]
            )
            agent_conditions.append(condition_i)

        # Stack: [batch, num_agents, 256]
        agent_conditions = torch.stack(agent_conditions, dim=1)

        #  Calculate attention Weight
        attention_scores = self.attention(agent_conditions)  # [batch, num_agents, 1]

        #  Apply mask (if any))
        if agent_mask is not None:
            attention_scores = attention_scores.masked_fill(~agent_mask.unsqueeze(-1), -1e9)

        attention_weights = F.softmax(attention_scores, dim=1)  # [batch, num_agents, 1]

        # Weighted integration
        weighted_condition = (agent_conditions * attention_weights).sum(dim=1)  # [batch, 256]

        #  If agent less than max_agents, Fill with zero
        if num_agents < self.max_agents:
            padded_conditions = torch.zeros(batch_size, self.max_agents, 256, device=device)
            padded_conditions[:, :num_agents] = agent_conditions
            multi_condition = self.multi_fusion(padded_conditions.view(batch_size, -1))
            #  Integration with weighted conditions
            final_condition = 0.7 * weighted_condition + 0.3 * multi_condition
        else:
            final_condition = weighted_condition

        return final_condition


# ============================================================
#  Test Functions
# ============================================================

def test_condition_encoder():
    """ Test Condition Encoder"""
    print("Testing SceneConditionEncoder...")

    batch_size = 4
    device = 'cpu'

    #  Create Test Data
    scene_feat = torch.randn(batch_size, 384, device=device)
    svo_angle = torch.tensor([[-30.0], [0.0], [45.0], [90.0]], device=device)
    inherent_danger = torch.tensor([[5.0], [10.0], [3.0], [8.0]], device=device)
    danger_target = torch.tensor([[10.0], [15.0], [8.0], [12.0]], device=device)

    #  Create Encoder
    encoder = SceneConditionEncoder()

    #  Encoding
    condition = encoder(scene_feat, svo_angle, inherent_danger, danger_target)

    print(f"Input shapes:")
    print(f"  scene_feat: {scene_feat.shape}")
    print(f"  svo_angle: {svo_angle.shape}")
    print(f"  inherent_danger: {inherent_danger.shape}")
    print(f"  danger_target: {danger_target.shape}")
    print(f"Output condition shape: {condition.shape}")
    print(f"Condition mean: {condition.mean().item():.4f}")
    print(f"Condition std: {condition.std().item():.4f}")

    #  Test Simple scene encoder
    print("\nTesting SimpleSceneEncoder...")

    ego_history = torch.randn(batch_size, 20, 5, device=device)
    agent_history = torch.randn(batch_size, 20, 5, device=device)

    simple_encoder = SimpleSceneEncoder()
    scene_feat_simple = simple_encoder(ego_history, agent_history)

    print(f"Simple encoder output shape: {scene_feat_simple.shape}")

    print("\nAll tests passed!")


if __name__ == "__main__":
    test_condition_encoder()
