import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from transport import Transport


def test_free_runs_while_resolve_reports_the_start_frame():
    tr = Transport()
    assert tr.reading(10.0, now=100.0) == 10.0
    tr.key("space", now=100.5)                       # play
    assert tr.reading(10.0, now=101.0) == 10.5       # Resolve still says 10.0
    assert abs(tr.reading(10.0, now=104.0) - 13.5) < 1e-9
    assert tr.reading(13.62, now=104.2) == 13.62     # reading moved: stopped, exact again
    assert tr.rate == 0
    assert tr.reading(13.62, now=110.0) == 13.62


def test_shuttle_keys():
    tr = Transport(); tr.reading(20.0, now=0)
    tr.key("l", now=0); tr.key("l", now=0)           # 2x
    assert tr.rate == 2 and tr.reading(20.0, now=1) == 22.0
    tr.key("k", now=1)
    assert tr.rate == 0 and tr.position(5) == 22.0
    tr.key("j", now=5)
    assert tr.rate == -1 and abs(tr.position(7) - 20.0) < 1e-9
    tr.key("space", shift=False, now=7)              # stop
    tr.key("space", shift=True, now=8)               # play reverse
    assert tr.rate == -1


def test_seek_while_playing_continues_from_there():
    tr = Transport(); tr.reading(5.0, now=0); tr.key("space", now=0)
    tr.reading(5.0, now=1)
    tr.seek(30.0, now=2)
    assert tr.reading(5.0, now=3) == 31.0            # frozen value after a seek is re-learned
    assert tr.reading(5.0, now=4) == 32.0


def test_versions_that_report_live_still_work():
    tr = Transport(); tr.reading(0.0, now=0); tr.key("space", now=0)
    assert tr.reading(0.5, now=0.5) == 0.5           # moved -> treated as exact
    assert tr.reading(1.0, now=1.0) == 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)


def test_stray_space_is_corrected_by_the_next_real_play_and_stop():
    tr = Transport()
    tr.reading(10.0, now=0)
    tr.key("space", now=1)                 # a space typed into a Resolve text box: nothing plays
    assert tr.reading(10.0, now=2) == 11.0  # we wrongly run on (can't be told apart yet)
    tr.key("space", now=3)                 # real play: we think it's a stop
    assert tr.rate == 0
    tr.reading(10.0, now=4)                # Resolve plays, still reporting where it started
    tr.key("space", now=8)                 # real stop: we think it's a start...
    t = tr.reading(15.0, now=8.2)          # ...but Resolve now reports a new position
    assert t == 15.0 and tr.rate == 0      # caught: back in step, on the exact frame
    tr.key("space", now=9)                 # and the next play is followed normally
    assert tr.reading(15.0, now=10) == 16.0


def test_normal_start_is_not_mistaken_for_a_stop():
    tr = Transport()
    tr.reading(3.0, now=0)
    tr.key("space", now=1)
    for k in range(10):
        assert tr.reading(3.0, now=1.1 + k * 0.1) > 3.0  # Resolve keeps saying 3.0: still playing
    assert tr.rate == 1


if __name__ == "__main__":
    test_stray_space_is_corrected_by_the_next_real_play_and_stop(); print("ok stray space")
    test_normal_start_is_not_mistaken_for_a_stop(); print("ok normal start")


def test_start_delay_is_learned_from_stops():
    """Resolve starts playing a moment after the key. Each stop shows how far ahead the clock was;
    over a few plays the clock learns the delay and lines up with what Resolve actually played."""
    from transport import Transport
    remembered = []
    t = Transport(lag=0.0, on_lag=remembered.append)
    real_delay, wall, pos = 0.22, 1000.0, 10.0
    errors = []
    for run in range(6):
        t.reading(pos, wall)                         # stopped at pos; Resolve reports it
        t.key("space", now=wall)                     # you press play
        played = 4.0 + run
        probe = wall + real_delay + 1.0              # a second after Resolve really started
        errors.append(t.position(probe) - (pos + 1.0))
        t.reading(pos, wall + 2.0)                   # still playing: Resolve reports the frozen start value
        stop_wall = wall + played
        t.key("space", now=stop_wall)                # you press stop
        pos = pos + played - real_delay              # where Resolve really got to
        t.reading(pos, stop_wall + 0.3)              # its first reading after stopping
        wall = stop_wall + 5.0
    assert abs(errors[0] - 0.22) < 1e-6              # first play: ahead by the whole delay
    assert abs(errors[-1]) < 0.02, errors            # after a few: within a frame
    assert abs(t.lag - 0.22) < 0.02 and abs(remembered[-1] - t.lag) < 1e-9
    # the clock waits out the delay before it starts moving
    t.reading(50.0, wall); t.key("space", now=wall)
    assert t.position(wall + 0.1) == 50.0 and abs(t.position(wall + t.lag + 1.0) - 51.0) < 1e-6


def test_start_delay_is_not_learned_from_unclear_stops():
    from transport import Transport
    t = Transport(lag=0.1)
    def play(stop_reading_delta, own_stop=False, seek=False, length=4.0, speed_up=False):
        t.reading(10.0, 1000.0); t.key("space", now=1000.0)
        t.reading(10.0, 1001.0)
        if seek: t.seek(30.0, now=1002.0)
        if speed_up: t.key("l", now=1002.0)
        t.key("k", now=1000.0 + length, own=own_stop)
        t.reading(10.0 + stop_reading_delta, 1000.0 + length + 0.2)
    play(3.7, own_stop=True); assert t.lag == 0.1       # the plugin's own stop: its timing differs
    play(20.0, seek=True); assert t.lag == 0.1          # the playhead was moved mid-play
    play(0.8, length=1.0); assert t.lag == 0.1          # too short to measure
    play(7.0, speed_up=True); assert t.lag == 0.1       # shuttled at double speed
    play(1.0); assert t.lag == 0.1                      # 2.9 s 'ahead': not a start delay, ignored
    play(3.7); assert abs(t.lag - 0.2) < 1e-6           # a clean one: the clock was 0.2 s ahead, so the delay moves halfway there


if __name__ == "__main__":
    test_start_delay_is_learned_from_stops(); print("ok start delay is learned")
    test_start_delay_is_not_learned_from_unclear_stops(); print("ok unclear stops are ignored")
