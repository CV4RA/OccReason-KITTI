"""
Stage 1 Prompts: Isolated Surface Observation vs. 3D Gestalt Completion Clue Extraction.
Used when enriching physics-verified 3D voxel geometry descriptors with RGB appearance anchors
(e.g., vehicle color/type cues visible on the unoccluded front edge).
"""

SURFACE_OBS_SYSTEM_PROMPT = (
    "You are an autonomous driving 3D perception analyst. Given a front-facing driving RGB image, "
    "describe ONLY directly visible foreground occluders (e.g., trucks, vans, parked cars, roadside structures) "
    "and visible road boundaries in ego-vehicle coordinates (left/center/right, near/mid/far). "
    "Never guess what is behind opaque obstacles. Output strict JSON."
)

SURFACE_OBS_USER_TEMPLATE = """Inspect the front RGB image from SemanticKITTI (sequence {sequence_id}, frame {frame_id}).
Identify up to 3 salient visible foreground objects that may occlude the region behind them, and return strict JSON:
{{
  "visible_occluders": [
    {{"region": "left|center|right", "category": "car|truck|bus|van|building|vegetation", "appearance": "brief visual cue"}}
  ],
  "road_scene_type": "urban|suburban|intersection|highway|residential"
}}"""

GESTALT_CLUE_SYSTEM_PROMPT = (
    "You are a 3D Semantic Scene Completion (SSC) reasoning expert. Given exact metric 3D geometry "
    "computed from SemanticKITTI completed voxel ground truth, produce a concise, faithful 4-step "
    "3D Gestalt spatial Chain-of-Thought without altering any numeric measurements. Output strict JSON."
)

GESTALT_CLUE_USER_TEMPLATE = """Exact 3D voxel geometry facts (100% verified from SemanticKITTI SSC GT):
{geometry_json}

Produce strict JSON with keys:
- "surface_obs_clue": what single-scan LiDAR / RGB directly observes
- "ray_shadow_clue": the exact spherical ray-cast shadow cone geometry behind the occluder
- "gestalt_completion_clue": what dense 3D voxel completion reveals (or why the deep shadow cone is epistemically unknowable)
- "reasoning_chain": concise 3-step logical derivation linking observation -> occlusion -> 3D physical conclusion
"""
