## Technical telemetry from the real wait loop. Not a training reward:
## a remote job's state is not caused by a local polling interval.
import std/[json, os, times]
import mini_ia

const PollLog* = "mini_ia.observations.jsonl"
const MaxPollLogBytes = 16 * 1024 * 1024

type PollState* = enum
  pending, queued, running, complete, failed, cancelled, unknown, requestError

proc classifyPoll*(status: string): PollState =
  case status
  of "pending": pending
  of "queued": queued
  of "running": running
  of "complete": complete
  of "error", "failed": failed
  of "cancelacknowledged", "cancelled", "canceled": cancelled
  else: unknown

proc observePoll*(m: MedidasKaggle, state: PollState, httpCode: int,
                  latencyMs: int64, previousDelaySec, baselineSec,
                  suggestionSec, consecutive404: int, timedOut: bool,
                  path = PollLog) =
  ## Single CLI process per history; no identifiers, payload, errors or secrets.
  let row = %*{
    "schema": 1, "kind": "kaggle_poll_observation",
    "ts": epochTime(),
    "inputs": [clamp(m.tempoDecorridoSec.float / 1800.0, 0.0, 1.0),
               clamp(m.falhasPoll.float / 5.0, 0.0, 1.0),
               (if m.statusMudouRecente: 1.0 else: 0.0)],
    "elapsed_sec": m.tempoDecorridoSec,
    "status_changed": m.statusMudouRecente,
    "consecutive_404_before": consecutive404,
    "state": $state, "http_code": (if httpCode > 0: %httpCode else: newJNull()),
    "request_ms": latencyMs,
    "previous_delay_sec": (if previousDelaySec >= 0: %previousDelaySec else: newJNull()),
    "baseline_interval_sec": baselineSec,
    "suggested_interval_sec": suggestionSec,
    "deadline_reached": timedOut,
    "action_applied": false, "reward": newJNull()
  }
  let line = $row & "\n"
  try:
    if symlinkExists(path) or dirExists(path): return
    if fileExists(path):
      let info = getFileInfo(path, followSymlink = false)
      if info.kind != pcFile or info.size > MaxPollLogBytes - line.len: return
    let f = open(path, fmAppend)
    defer: f.close()
    f.write(line)
  except CatchableError:
    discard
