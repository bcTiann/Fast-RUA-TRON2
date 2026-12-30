"""TRON2 diagnostics on top of the pinned Fast-RUA episode implementation."""

from rua_harness.runtime.episode import Episode

from . import CHAPTER_PROMPTS


class RealEpisode(Episode):
    image_delta = False
    _previous_cell: tuple[str, str] | None = None
    _previous_turn = 0
    _repetitions = 0

    def _setup(self) -> None:
        super()._setup()
        if self.image_delta:
            from rua_harness.runtime.image_delta import ImageDelta
            self.gateway.image_delta = ImageDelta()
        sandbox = self.kernel.sandbox_note
        if "files limited" not in sandbox or "no network" not in sandbox:
            raise RuntimeError(f"The official cell sandbox is unavailable: {sandbox}")

    def _cell(self, code: str) -> str:
        # Always run the cell. Log repeated results without changing the model-facing reply.
        step = self.session.step
        pictures = len(self.turn_pictures)
        answer = super()._cell(code)
        # Harness appends a changing step/reply footer after the output and error.
        body, _, status = answer.rpartition("\n— ")
        if self.session.info.get("prompt_version") in CHAPTER_PROMPTS:
            prefix = f"step {self.session.step} of None"
            if status.startswith(prefix):
                answer = body + f"\n— SDK commands {self.session.step}" + status[len(prefix):]
        if (self.session.step != step or len(self.turn_pictures) != pictures
                or self.session.over or "session was restarted" in status):
            self._previous_cell = None
            return answer

        key = (code.strip(), body if status else answer)
        repeated = self.turns == self._previous_turn + 1 and self._previous_cell == key
        self._previous_turn = self.turns
        self._previous_cell = key
        self._repetitions = self._repetitions + 1 if repeated else 1
        if not repeated:
            return answer

        self.rec.event({"kind": "repeat_feedback", "turn": self.turns, "count": self._repetitions})
        return answer
