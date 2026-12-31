"""Non-invasive runtime hook that activates VISTA v1 without modifying upstream RUABench or RPent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import VistaConfig
from .prompts import build_vista_prompt_sections
from .toolkit_vista import SingleArmVistaPyRuaToolkit
from .visual_harness import VistaVisualHarnessCapability


_INSTALLED = False


def install_vista_hooks(config: VistaConfig) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    # 1) Route single-arm RUABenchPyRuaToolkit -> SingleArmVistaPyRuaToolkit
    import robots._ruabench_common.tools.pyrua as pyrua_mod
    import robots._ruabench_common.robot_spec as spec_mod

    orig_new = pyrua_mod.RUABenchPyRuaToolkit.__new__

    def _vista_new(cls, *, env, dashboard_events, memory, output_dir, **extra):
        if cls is pyrua_mod.RUABenchPyRuaToolkit:
            return SingleArmVistaPyRuaToolkit(
                vista_config=config,
                env=env,
                dashboard_events=dashboard_events,
                memory=memory,
                output_dir=output_dir,
                **extra,
            )
        return orig_new(cls, env=env, dashboard_events=dashboard_events, memory=memory, output_dir=output_dir, **extra)

    # Also patch factory in robot_spec so tool_overrides pass cleanly into SingleArmVistaPyRuaToolkit
    orig_get_toolkit = spec_mod.get_toolkit

    def _vista_get_toolkit(*, tool_overrides=None, use_bimanual_toolkit=False, **kwargs):
        if not use_bimanual_toolkit:
            # Intercept SingleArmPyRuaToolkit construction in code mode
            import robots._ruabench_common.tools.toolkit_single as ts_mod
            orig_cls = ts_mod.SingleArmPyRuaToolkit

            class _PatchedSingleArmPyRuaToolkit(SingleArmVistaPyRuaToolkit):
                def __init__(self, **tk_kwargs):
                    super().__init__(vista_config=config, **tk_kwargs)

            ts_mod.SingleArmPyRuaToolkit = _PatchedSingleArmPyRuaToolkit
            try:
                return orig_get_toolkit(
                    tool_overrides=tool_overrides,
                    use_bimanual_toolkit=False,
                    **kwargs,
                )
            finally:
                ts_mod.SingleArmPyRuaToolkit = orig_cls
        return orig_get_toolkit(
            tool_overrides=tool_overrides,
            use_bimanual_toolkit=use_bimanual_toolkit,
            **kwargs,
        )

    spec_mod.get_toolkit = _vista_get_toolkit
    pyrua_mod.RUABenchPyRuaToolkit.__new__ = _vista_new

    # 1b) Align wait_for_ready startup timeout with env.get_env_meta (900s) so cold MDL shader
    #     compilations (e.g., chemistry_lab) are never killed prematurely at 300s.
    orig_wait_for_ready = spec_mod.wait_for_ready

    def _vista_wait_for_ready(rpc, timeout_s=900, **kwargs):
        eff = max(int(timeout_s or 0), 900)
        return orig_wait_for_ready(rpc, timeout_s=eff, **kwargs)

    spec_mod.wait_for_ready = _vista_wait_for_ready

    # 2) Append general VISTA + Zero-Tax Tracking guidance to panda code_system_prompt
    import robots.ruabench_panda_gripper.prompts.code_policy as cp_mod

    orig_code_prompt = cp_mod.code_system_prompt

    def _vista_code_prompt(variables=None):
        base = dict(orig_code_prompt(variables=variables))
        base.update(build_vista_prompt_sections(config))
        return base

    cp_mod.code_system_prompt = _vista_code_prompt

    # 3) Replace blind SlidingWindowCompaction(80, 40) in ApiAgentLoop._solve with VistaVisualHarnessCapability
    if config.enable_vista_harness:
        import rpent.planner.api_loop as api_loop_mod

        orig_solve = api_loop_mod.ApiAgentLoop._solve
        orig_compaction = api_loop_mod.SlidingWindowCompaction

        async def _vista_solve(self, system_prompt, user_message, toolkit, max_turns, interaction):
            inner = getattr(toolkit, "_toolkit", toolkit)
            # Wire active API endpoint / model / key into v3 VisualCritic automatically (zero duplication)
            critic = getattr(inner, "visual_critic", None)
            if critic is not None:
                try:
                    import os
                    base_url = (
                        getattr(self, "base_url", None)
                        or getattr(getattr(self, "config", None), "base_url", None)
                        or os.environ.get("OPENAI_BASE_URL")
                    )
                    model_name = (
                        getattr(self, "model", None)
                        or getattr(getattr(self, "config", None), "model", None)
                    )
                    if model_name is not None and not isinstance(model_name, str):
                        model_name = getattr(model_name, "model_name", None) or str(model_name)
                    critic.configure(
                        base_url=base_url,
                        api_key=os.environ.get("OPENAI_API_KEY"),
                        model=model_name,
                    )
                except Exception:
                    pass
            provider = getattr(inner, "vista_state_provider", None)
            vdir = getattr(inner, "vista_dir", None)
            stats_path = (Path(vdir) / "harness_stats.jsonl") if vdir is not None else None

            def _make_vista_cap(*args: Any, **kwargs: Any):
                return VistaVisualHarnessCapability(
                    config=config,
                    state_provider=provider,
                    stats_path=stats_path,
                    max_turns=int(max_turns) if max_turns else None,
                )

            api_loop_mod.SlidingWindowCompaction = _make_vista_cap
            try:
                return await orig_solve(self, system_prompt, user_message, toolkit, max_turns, interaction)
            finally:
                api_loop_mod.SlidingWindowCompaction = orig_compaction

        api_loop_mod.ApiAgentLoop._solve = _vista_solve
