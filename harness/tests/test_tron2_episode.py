"""Run the pinned Harness reply path with a scripted kernel, without opening a bridge."""

import json
from types import SimpleNamespace

import pytest



@pytest.fixture
def reply(tmp_path):
    from rua_harness.runtime.episode import Settings

    from rua_harness.real.tron2.episode import RealEpisode

    session = SimpleNamespace(
        step=0, step_limit=None, frames=lambda: {}, over=False, info={},
        deadline_budgets=1, record_name=lambda: None,
    )
    episode = RealEpisode(session, Settings(), tmp_path)

    def send(turn, code="print(value)", output="42", *, error="", image=False, motion=False):
        def run(source):
            assert source == code
            if motion:
                session.step += 1
            if image:
                episode.turn_pictures.append(object())
            return SimpleNamespace(
                output=output, error=error, calls=[], elapsed=0, restarted=False, stopped=False,
            )

        episode.turns = turn
        episode.turn_pictures = []
        episode.kernel = SimpleNamespace(run=run)
        return episode._answer_inner({"function": {"name": "python", "arguments": json.dumps({"code": code})}})

    return send, episode


def test_same_output_on_consecutive_turns_logs_without_changing_replies(reply):
    send, episode = reply
    assert "Repeated result" not in send(1)
    assert send(2) == f"42\n— step 0 of None · reply 2 of {episode.s.max_turns}"
    assert "Repeated result" not in send(3)
    assert episode.cells == 3
    assert not episode.session.over
    assert episode.finish is None
    events = [json.loads(line) for line in (episode.rec.dir / "events.jsonl").read_text().splitlines()]
    assert [e["turn"] for e in events if e["kind"] == "repeat_feedback"] == [2, 3]
    assert "Repeated result" not in send(4, output="43")
    assert "Repeated result" not in send(5, code="print(other)", output="43")
    assert "Repeated result" not in send(7, code="print(other)", output="43")


def test_repeated_errors_and_distinct_tools_in_one_reply(reply):
    send, _ = reply
    assert "Repeated result" not in send(1, error="invalid input")
    assert "Repeated result" not in send(1, error="invalid input")
    assert "Repeated result" not in send(2, error="different input")
    assert "Repeated result" not in send(3, error="different input")


@pytest.mark.parametrize("change", [{"motion": True}, {"image": True}])
def test_new_images_or_sdk_commands_reset_even_when_text_is_identical(reply, change):
    send, episode = reply
    assert "Repeated result" not in send(1)
    assert "Repeated result" not in send(2, **change)
    assert "Repeated result" not in send(3, **change)
    assert "Repeated result" not in send(4)
    assert episode.cells == 4
    assert episode.session.step == (2 if "motion" in change else 0)


def test_reviewed_prompt_shows_commands_without_fake_step_limit(reply):
    send, episode = reply
    episode.session.info["prompt_version"] = "tron2"
    output = send(1, motion=True)
    assert "SDK commands 1" in output
    assert "of None" not in output
