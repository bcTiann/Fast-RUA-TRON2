"""Real robots: RuaHarness's robot calls on hardware, through the software that runs it.

:mod:`.urai`: a robot behind a URAI service (it plans and executes; RuaHarness keeps the rest).
:mod:`.tron2`: TRON2 dual-arm hardware via the LimX SDK and three RGB-D cameras.
:mod:`.franka`: one FR3 through the existing DROID controller and calibrated ZED cameras, read-only by default.
"""
