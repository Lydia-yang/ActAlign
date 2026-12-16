# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Junqiu YU / Fudan University] in [2025]. 
# Design and Merged by [Jinhui YE / HKUST University] in [2025].
"""
Qwen-GR00T Framework
A lightweight implementation that Qwen-VL + Flow-matching head to directly predict continuous actions
Flow-matching header is copyright from GR00T N1.5,
"""
import sys
from pathlib import Path

# Add workspace root to Python path if not already there
_workspace_root = Path(__file__).parent.parent.parent.parent
if str(_workspace_root) not in sys.path:
    sys.path.insert(0, str(_workspace_root))

from typing import List
from tqdm import tqdm
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image



from starVLA.training.trainer_utils import initialize_overwatch
from deployment.model_server.tools.image_tools import to_pil_preserve

logger = initialize_overwatch(__name__)

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.modules.action_model.GR00T_ActionHeader import get_action_model, FlowmatchingActionHead
from starVLA.model.modules.action_model.MLP_ActionHeader import MLPResNet
from starVLA.training.trainer_utils.trainer_tools import resize_images
from starVLA.model.tools import FRAMEWORK_REGISTRY


@FRAMEWORK_REGISTRY.register("QwenGR00TDifAction")
class Qwen_GR00T_DifAction(baseframework):
    """
    Multimodal vision-language-action model.

    Components:
      - Qwen2.5 VL interface for fused language/vision token embeddings
      - Layer-wise QFormer for multi-layer feature aggregation
      - DINO encoder for dense multi-view spatial tokens
      - DiT diffusion head for future action sequence modeling

    Focus: Predict future continuous actions conditioned on images + instruction.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """
        Construct all submodules and cache key configuration values.

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
            **kwargs: Reserved for future overrides (unused).
        """
        super().__init__()
        self.config = config
        self.qwen_vl_interface = get_vlm_model(config=self.config)
        # align dims --> we should put them to config or no?
        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = self.qwen_vl_interface.model.config.hidden_size

        self.action_model: FlowmatchingActionHead = get_action_model(config=self.config)  # 修复后续引用

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size

        # Action Head
        self.config.framework.action_model.action_hidden_dim = self.qwen_vl_interface.model.config.hidden_size
        self.config.framework.action_model.half = self.config.framework.action_model.get("half", False)
        self.action_token_template = self.config.framework.action_model.get(
            "action_token_template",
            "<robot_action_{token_id}>",
        )
        self.action_token_pad_token_id = self.config.framework.action_model.get(
            "action_token_pad_token_id",
            0,
        )
        self.action_decoder_input_proj = self._build_action_decoder_input_proj(
            input_dim=self.qwen_vl_interface.model.config.hidden_size,
            output_dim=self.action_model.action_decoder.layer1.in_features,
        )
        self.mlp_action_token_prompt_template = self.config.framework.action_model.get(
            "mlp_action_token_prompt_template",
            #"{action_tokens}",
            " Please predict the next {chunk_len} robot actions: <action>{action_tokens}<action>.",
        )

    def _build_action_decoder_input_proj(self, input_dim: int, output_dim: int) -> nn.Module:
        action_model_cfg = self.config.framework.action_model
        proj_type = str(
            action_model_cfg.get(
                "action_decoder_input_proj_type",
                action_model_cfg.get("action_decoder_input_mapping_type", "linear"),
            )
        ).lower()

        if proj_type == "linear":
            return nn.Linear(input_dim, output_dim)

        if proj_type in {"mlp", "mlpresnet", "mlp_resnet"}:
            hidden_dim = action_model_cfg.get("action_decoder_input_proj_hidden_dim", None)
            hidden_dim = int(hidden_dim) if hidden_dim is not None else max(input_dim, output_dim)
            num_blocks = int(
                action_model_cfg.get(
                    "action_decoder_input_proj_num_blocks",
                    action_model_cfg.get("action_decoder_input_proj_num_layers", 0),
                )
            )
            return MLPResNet(
                num_blocks=num_blocks,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
            )

        raise ValueError(
            "Unsupported action_decoder_input_proj_type "
            f"'{proj_type}'. Expected 'linear', 'mlp', 'mlpresnet', or 'mlp_resnet'."
        )
    
    def _decode_with_frozen_action_decoder(self, x):
        decoder = self.action_model.action_decoder
        x = F.linear(x, decoder.layer1.weight.detach(), decoder.layer1.bias.detach())
        x = F.relu(x)
        x = F.linear(x, decoder.layer2.weight.detach(), decoder.layer2.bias.detach())
        return x

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        """

        """
        batch_images = [example["image"] for example in examples]  #  [B，[PLT]]
        instructions = [example["lang"] for example in examples]  # [B, str]
        actions = [example["action"] for example in examples]  # label [B， len, 7]
        
        state = [example["state"] for example in examples] if "state" in examples[0] else None  # [B, 1, state_dim]
        

        # Step 1: QWenVL input format
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            #qwenvl_outputs = self.qwen_vl_interface(
            #    **qwen_inputs,
            #    output_attentions=False,
            #    output_hidden_states=True,
            #    return_dict=True,
            #)
            # last_hidden_state: [B, seq_len, H]
            #last_hidden = qwenvl_outputs.hidden_states[-1]   # [B, L, H]

            mlp_action_token_instructions = self._build_mlp_action_token_instructions(instructions)
            qwen_mlp_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
                images=batch_images,
                instructions=mlp_action_token_instructions,
            )
            qwenvl_mlp_outputs = self.qwen_vl_interface(
                **qwen_mlp_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_mlp_outputs.hidden_states[-1]
            action_token_hidden_states = self.get_qwenvl_action_token_hidden_states(
                last_hidden_states=qwenvl_mlp_outputs.hidden_states[-1],
                input_ids=qwen_mlp_inputs["input_ids"],
            )["action_token_hidden_states"]

            # actions = torch.tensor(
            #     np.array(actions), device=last_hidden.device, dtype=last_hidden.dtype
            # )  # [B, T_full, action_dim]
            # actions_target = actions[:, -(self.future_action_window_size+1):, :]  # (B, chunk_len, action_dim)

            

        # Step 4: Action Expert Forward and Loss
        with torch.autocast("cuda", dtype=torch.float32):
            actions = torch.tensor(
               np.array(actions), device=last_hidden.device, dtype=last_hidden.dtype
            )  # [B, T_full, action_dim]
            actions_target = actions[:, -(self.future_action_window_size+1):, :]  # (B, chunk_len, action_dim)

            repeated_diffusion_steps = (
                self.config.trainer.get("repeated_diffusion_steps", 4) if self.config and self.config.trainer else 4
            )
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            last_hidden_repeated = last_hidden.repeat(repeated_diffusion_steps, 1, 1)
            
            state_repeated = None
            if state is not None:
                state = torch.tensor(
                    np.array(state), device=last_hidden.device, dtype=last_hidden.dtype
                )
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)

            action_loss = self.action_model(last_hidden_repeated, actions_target_repeated, state_repeated)  # (B, chunk_len, action_dim)
            action_decoder_inputs = self.action_decoder_input_proj(action_token_hidden_states)
            pred_actions = self.action_model.action_decoder(action_decoder_inputs)
            #pred_actions = self._decode_with_frozen_action_decoder(action_decoder_inputs)
            action_aux_loss = F.l1_loss(pred_actions, actions_target)

        
        action_aux_loss_weight = self.config.trainer.loss_scale.get("vlm", 0.1)
        total_action_loss = action_loss + action_aux_loss_weight * action_aux_loss

        return {"action_loss": total_action_loss}

    def _build_mlp_action_token_instructions(self, instructions: List[str]) -> List[str]:
        action_tokens = ''.join(
            self.action_token_template.format(token_id=int(self.action_token_pad_token_id))
            for _ in range(self.chunk_len)
        )
        prompt_suffix = self.mlp_action_token_prompt_template.format(
            chunk_len=self.chunk_len,
            action_tokens=action_tokens,
        )
        return [instruction + prompt_suffix for instruction in instructions]

    def get_qwenvl_action_token_hidden_states(
        self,
        last_hidden_states: torch.Tensor,
        input_ids: torch.Tensor
    ):
        """
        Extract action-token hidden states from the last QwenVL hidden layer.

        Args:
            last_hidden_states:
                Tensor of shape [B, L, H].
            input_ids:
                Tensor of shape [B, L], aligned with ``last_hidden_states``.

        Returns:
            dict:
                action_token_hidden_states:
                    Mean pooled tensor of shape [B, H].
                action_token_mask:
                    Bool tensor of shape [B, L], marking action-token positions
                    in the original QwenVL sequence.
                action_token_lengths:
                    Long tensor of shape [B], number of action tokens per sample.
        """
        if last_hidden_states.dim() != 3:
            raise ValueError(
                f"Expected last_hidden_states to have shape [B, L, H], got {tuple(last_hidden_states.shape)}"
            )
        if input_ids.dim() != 2:
            raise ValueError(f"Expected input_ids to have shape [B, L], got {tuple(input_ids.shape)}")
        if last_hidden_states.shape[:2] != input_ids.shape:
            raise ValueError(
                "last_hidden_states and input_ids must align on batch and sequence dims, "
                f"got {tuple(last_hidden_states.shape[:2])} vs {tuple(input_ids.shape)}"
            )

        action_token_mask = self._get_action_token_mask(input_ids)
        action_token_counts = action_token_mask.sum(dim=1)

        if action_token_counts.numel() == 0 or int(action_token_counts.min().item()) == 0:
            raise RuntimeError("No action tokens were found in the QwenVL inputs.")

        pooled_action_token_hidden_states = torch.stack(
            [
                last_hidden_states[idx][action_token_mask[idx]]
                for idx in range(last_hidden_states.shape[0])
            ],
            dim=0,
        )

        return {
            "action_token_hidden_states": pooled_action_token_hidden_states,
            "action_token_mask": action_token_mask,
            "action_token_lengths": action_token_counts,
        }
    
    def _get_action_token_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        action_token_min = self.qwen_vl_interface._ACTION_TOKEN_MIN
        action_token_max = self.qwen_vl_interface._ACTION_TOKEN_MAX
        return (input_ids >= action_token_min) & (input_ids <= action_token_max)

    @torch.inference_mode()
    def predict_action(
        self,
        examples: List[dict],
        **kwargs: str,
    ) -> np.ndarray:
        """
        Steps:
          1. Resize images to training resolution (if specified)
          2. Encode with QwenVL (hidden states retained)
          6. Return normalized action trajectory
        Returns:
            dict:
                normalized_actions (np.ndarray): Shape [B, T, action_dim], diffusion-sampled normalized actions.
        """
        if type(examples) is not list:
            examples = [examples]
        batch_images = [to_pil_preserve(example["image"]) for example in examples]  #  [B，[PLT]]
        instructions = [example["lang"] for example in examples]  # [B, str]
    
        state = [example["state"] for example in examples] if "state" in examples[0] else None  # [B, 1, state_dim]
        
        train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)
    
        # Step 1: QWenVL input format
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        mlp_action_token_instructions = self._build_mlp_action_token_instructions(instructions)
        qwen_mlp_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
                images=batch_images,
                instructions=mlp_action_token_instructions,
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_mlp_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )

            # last_hidden_state: [B, seq_len, H]
            last_hidden = qwenvl_outputs.hidden_states[-1]   # [B, L, H]

        state = torch.from_numpy(np.array(state)).to(last_hidden.device, dtype=last_hidden.dtype) if state is not None else None
        
        # Step 4: Action Expert Forward
        with torch.autocast("cuda", dtype=torch.float32):
            pred_actions = self.action_model.predict_action(last_hidden, state)  # (B, chunk_len, action_dim)

        normalized_actions = pred_actions.detach().cpu().numpy()
        return {"normalized_actions": normalized_actions}



if __name__ == "__main__":
    from omegaconf import OmegaConf
    import debugpy
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default="./examples/Robotwin/train_files/starvla_cotrain_robotwin.yaml", help="Path to YAML config")
    args, clipargs = parser.parse_known_args()

    debugpy.listen(("0.0.0.0", 10092))
    print("🔍 Rank 0 waiting for debugger attach on port 10092...")
    debugpy.wait_for_client()
    args.config_yaml = "examples/MultiRobot/train_files/starvla_cotrain_multiRobot.yaml"
    cfg = OmegaConf.load(args.config_yaml)
    # try get model
    # cfg.framework.action_model.action_hidden_dim = 2048

    # cfg.framework.qwenvl.base_vlm = "./playground/Pretrained_models/Florence-2-large"
    

    model: Qwen_GR00T = Qwen_GR00T(cfg)
    print(model)



    # fake sample 
    image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    # Create a sample
    sample = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16), # action_chunk, action_dim
        "image": [image], # three views
        "lang": "Put all the toys in the child's room - the three board games (two on the bed and one on the table), the two jigsaw puzzles on the table, and the tennis ball on the table - inside the toy box on the table in the child's room.",
        # "state" : np.random.uniform(-1, 1, size=(1, 7)).astype(np.float16), # chunk, state_dim
    }
    sample2 = {
        "action": np.random.uniform(-1, 1, size=(16, 7)).astype(np.float16), # action_chunk, action_dim
        "image": [image], # three views
        "lang": "Put all the toys in the child's room - the three board games (two on the bed and one on the table), the two jigsaw puzzles on the table, and the tennis ball on the table - inside the toy box on the table in the child's room.",
        # "state" : np.random.uniform(-1, 1, size=(1, 7)).astype(np.float16), # chunk, state_dim
    }

    batch  = [sample, sample2]  # batch size 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    forward_output = model(batch)
    action_loss = forward_output['action_loss']
    print(f"Action Loss: {action_loss.item()}")

    # test predict action
    predict_output = model.predict_action(examples=[sample]) #, state=[batch[0]["state"]]
    normalized_actions = predict_output['normalized_actions']
    print(f"Unnormalized Action: {normalized_actions}")

    # # Advance: try forward model with dataloader
    # # can be fake sample， but here get from dataloader for simpler
    vla_dataset_cfg = cfg.datasets.vla_data
    from torch.utils.data import DataLoader
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn
    cfg.datasets.vla_data.include_state = "False"
    dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)

    train_dataloader = DataLoader(
        dataset,
        batch_size=2,
        num_workers=1,  # For Debug
        collate_fn=collate_fn,
    )
    # forward model with dataloader
    for batch in tqdm(train_dataloader, desc="Processing Batches"):
        # try get model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model(batch)
        # break

    action = model.predict_action(examples=batch)
    print("Finished")
