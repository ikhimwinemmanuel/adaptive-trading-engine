from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from alpaca.data.enums import DataFeed

from scripts.report_forward_002_iex import report
from trading_engine.data.alignment import REQUIRED_SYMBOLS
from trading_engine.data.models import OHLCVBar
from trading_engine.data.session_filter import get_nyse_regular_sessions, phase_one_bar_starts
from trading_engine.forward.engine import ForwardEngine, STRATEGIES
from trading_engine.forward.forward_002_iex import (
    COMPARABILITY_WARNING, EXPERIMENT_ID, WARMUP_START, build_iex_warmup,
    experiment_root, fetch_iex_completed_bars,
)
from trading_engine.forward.io import read_bars_csv
from trading_engine.forward.state import StateIntegrityError


def bars_for_days(days):
    rows = []
    for number, day in enumerate(days):
        session = get_nyse_regular_sessions(day, day)[day]
        for index, timestamp in enumerate(phase_one_bar_starts(session)):
            for symbol in REQUIRED_SYMBOLS:
                price = 100 + number + index + REQUIRED_SYMBOLS.index(symbol) / 10
                rows.append(OHLCVBar(symbol, timestamp, price, price, price, price, 1000))
    return tuple(sorted(rows, key=lambda bar: (bar.timestamp, bar.symbol)))


class Client:
    def __init__(self, bars=()): self.bars, self.calls = tuple(bars), []
    def fetch_bars(self, symbols, start, end, *, feed):
        self.calls.append((tuple(symbols), start, end, feed)); return list(self.bars)


class Forward002IEXTests(unittest.TestCase):
    def test_experiment_directories_are_isolated(self):
        root = Path("C:/repo")
        self.assertEqual(experiment_root(root), root / "data/forward/FORWARD-002-IEX")
        self.assertNotEqual(experiment_root(root), root / "data/forward")

    def test_future_activation_fails_before_api_access(self):
        client = Client()
        with TemporaryDirectory() as directory:
            base = Path(directory)
            with self.assertRaisesRegex(ValueError, "cannot be built before activation"):
                build_iex_warmup(client, root=Path.cwd(),
                    activation=datetime(2026, 11, 9, 14, 30, tzinfo=timezone.utc),
                    output_path=base / "warm.csv", metadata_path=base / "meta.json",
                    now_utc=datetime(2026, 11, 7, tzinfo=timezone.utc))
        self.assertEqual(client.calls, [])

    def test_feed_is_exactly_iex_and_sip_is_rejected_before_access(self):
        client = Client()
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "requires IEX exactly"):
                build_iex_warmup(client, root=Path.cwd(),
                    activation=datetime(2026, 10, 15, tzinfo=timezone.utc),
                    output_path=Path(directory) / "w.csv", metadata_path=Path(directory) / "m.json",
                    feed=DataFeed.SIP, now_utc=datetime(2026, 10, 16, tzinfo=timezone.utc))
        self.assertEqual(client.calls, [])

    def test_iex_warmup_contract_and_performance_exclusion(self):
        days = sorted(get_nyse_regular_sessions(date(2026, 9, 1), date(2026, 10, 14)))
        source = bars_for_days(days)
        client = Client(source); activation = datetime(2026, 10, 15, tzinfo=timezone.utc)
        with TemporaryDirectory() as directory:
            base = Path(directory); warm, meta = base / "warm.csv", base / "meta.json"
            build_iex_warmup(client, root=Path.cwd(), activation=activation,
                output_path=warm, metadata_path=meta,
                now_utc=datetime(2026, 10, 16, tzinfo=timezone.utc))
            metadata = json.loads(meta.read_text())
            self.assertEqual(client.calls[0][1], WARMUP_START)
            self.assertEqual(client.calls[0][3], DataFeed.IEX)
            self.assertEqual(metadata["feed"], "iex")
            self.assertEqual(metadata["warmup_start"], WARMUP_START.isoformat())
            engine = ForwardEngine(activation, feed="iex"); engine.warm_up(read_bars_csv(warm))
            self.assertTrue(all(not engine.brokers[n].fills for n in STRATEGIES))
            self.assertTrue(all(not engine.equity[n] for n in STRATEGIES))

    def test_inherited_long_suppression_and_fresh_transition(self):
        activation = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)
        engine = ForwardEngine(activation, feed="iex")
        for symbol in REQUIRED_SYMBOLS:
            engine.regime[symbol] = "LONG"; engine.suppress_inherited[symbol] = True
            engine.ema[symbol]["fast"].value = 110; engine.ema[symbol]["slow"].value = 100
        def panel(at, price):
            return tuple(OHLCVBar(s, at, price, price, price, price, 1) for s in REQUIRED_SYMBOLS)
        engine.process(panel(activation, 100), observed_at=activation + timedelta(hours=1))
        self.assertTrue(all(not engine.brokers[n].fills for n in STRATEGIES))
        for s in REQUIRED_SYMBOLS: engine.ema[s]["fast"].value = 0
        t1 = activation + timedelta(hours=1); engine.process(panel(t1, 50), observed_at=t1 + timedelta(hours=1))
        for s in REQUIRED_SYMBOLS: engine.ema[s]["fast"].value = 200
        t2 = t1 + timedelta(hours=1); engine.process(panel(t2, 100), observed_at=t2 + timedelta(hours=1))
        t3 = t2 + timedelta(hours=1); engine.process(panel(t3, 100), observed_at=t3 + timedelta(hours=1))
        self.assertEqual(len(engine.brokers[STRATEGIES[0]].fills), 4)

    def test_state_files_are_independent_and_restart_is_deterministic(self):
        activation = datetime(2024, 1, 2, 15, tzinfo=timezone.utc)
        with TemporaryDirectory() as directory:
            root = Path(directory); one = root / "forward001.json"; two = root / "FORWARD-002-IEX/state/x.json"
            ForwardEngine(activation, feed="sip").save(one); original = one.read_bytes()
            engine = ForwardEngine(activation, feed="iex"); engine.save(two)
            self.assertEqual(ForwardEngine.restore(two).to_dict(), engine.to_dict())
            self.assertEqual(one.read_bytes(), original)
            envelope = json.loads(two.read_text()); envelope["state"]["feed"] = "sip"
            two.write_text(json.dumps(envelope))
            with self.assertRaises(StateIntegrityError): ForwardEngine.restore(two)

    def test_completed_fetch_excludes_incomplete_and_uses_iex(self):
        day = date(2026, 10, 1); starts = phase_one_bar_starts(get_nyse_regular_sessions(day, day)[day])
        raw = tuple(OHLCVBar(s, t, 100, 100, 100, 100, 1)
                    for t in starts[2:5] for s in REQUIRED_SYMBOLS)
        client = Client(raw); observed = starts[4] + timedelta(minutes=30)
        with TemporaryDirectory() as directory:
            result = fetch_iex_completed_bars(client, last_processed_timestamp=starts[1],
                observed_at=observed, output_path=Path(directory) / "batch.csv")
            self.assertEqual(client.calls[0][3], DataFeed.IEX)
            self.assertTrue(all(bar.timestamp + timedelta(hours=1) <= observed for bar in result))

    def test_reporting_warning_is_persisted_and_read_only(self):
        engine = ForwardEngine(datetime(2024, 1, 2, 15, tzinfo=timezone.utc), feed="iex")
        before = engine.to_dict(); result = report(engine)
        self.assertEqual(result["experiment_id"], EXPERIMENT_ID)
        self.assertEqual(result["comparability_warning"], COMPARABILITY_WARNING)
        self.assertEqual(before, engine.to_dict())

    def test_ledgers_safety_and_no_real_order_interface(self):
        engine = ForwardEngine(datetime(2024, 1, 2, 15, tzinfo=timezone.utc), feed="iex")
        self.assertIsNot(engine.brokers[STRATEGIES[0]], engine.brokers[STRATEGIES[1]])
        for broker in engine.brokers.values():
            self.assertTrue(all(s.cash >= 0 and s.shares >= 0 for s in broker.sleeves.values()))
            self.assertFalse(hasattr(broker, "submit_order"))

    def test_configuration_and_scripts_never_reference_forward001_runtime(self):
        config = json.loads(Path("config/forward_002_iex.json").read_text())
        self.assertEqual(config["feed"], "iex"); self.assertEqual(config["experiment_id"], EXPERIMENT_ID)
        for script in ("init_forward_002_iex.py", "fetch_forward_002_iex_bars.py",
                       "process_forward_002_iex_bars.py", "report_forward_002_iex.py"):
            text = (Path("scripts") / script).read_text(encoding="utf-8")
            self.assertNotIn("FORWARD-001.json", text)
        fetch_source = Path("scripts/fetch_forward_002_iex_bars.py").read_text(encoding="utf-8")
        process_source = Path("scripts/process_forward_002_iex_bars.py").read_text(encoding="utf-8")
        self.assertIn('base / "bars"', fetch_source)
        self.assertIn("isolated bars directory", process_source)
