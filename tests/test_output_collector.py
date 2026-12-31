"""Buffering between the scheduler and a slower streaming consumer."""

from vmlx_engine.output_collector import RequestOutputCollector
from vmlx_engine.request import RequestOutput


def test_coalescing_keeps_terminal_metadata_and_combines_deltas():
    collector = RequestOutputCollector()
    collector.put(RequestOutput(request_id="r", new_token_ids=[1], new_text="a"))
    terminal = RequestOutput(
        request_id="r",
        new_token_ids=[2],
        new_text="b",
        output_token_ids=[1, 2],
        output_text="ab",
        finished=True,
        finish_reason="stop",
        stop_sequence="END",
        generated_at=12.5,
        prefill_usage={"tokens": 8, "seconds": 0.5},
        spec_stats={"accepted": 1},
    )
    collector.put(terminal)

    merged = collector.get_nowait()
    assert merged is not None
    assert merged.new_text == merged.output_text == "ab"
    assert merged.new_token_ids == merged.output_token_ids == [1, 2]
    assert merged.finished and merged.finish_reason == "stop"
    assert merged.stop_sequence == "END"
    assert merged.generated_at == terminal.generated_at
    assert merged.prefill_usage == terminal.prefill_usage
    assert merged.spec_stats == terminal.spec_stats
    assert collector.get_nowait() is None
