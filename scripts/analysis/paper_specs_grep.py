"""Regex checks for the A89 literature table (sensors, hardware and compute of the cited papers).

Reads the CSV and the library index in the experiment archive and the plain-text extractions of the PDFs, and never reads the PDFs
themselves. Three modes:

  verify   Every source entry (field, location, quote) must appear in the paper's text, and every number in a
           value cell must appear in the paper's text. Quotes are compared after normalising PDF artefacts
           (ligatures, soft hyphens, line-break hyphens, quote marks, dashes, whitespace), with a second pass that
           ignores all non-alphanumerics. Misses are written to verify_report.csv for a human to read in context.
  missing  Every cell that says "not reported" (or similar) is searched in the paper's text with the regex
           category for that field. Hits are candidates for a value the extraction missed. Written to
           missing_hits.csv.
  near     For each quote verify could not find: the closest window of the text and its similarity.
  ctx      Print the lines around every match of a regex in one paper (the way to read a hit in context).
  grepnum  Every line where one number appears in any spelling number_variant_pattern allows.
  hits     Print every category hit (loose word categories) for one paper key.

Usage:
  py -I scripts/analysis/paper_specs_grep.py verify  [--only-unverified] [--out DIR]
  py -I scripts/analysis/paper_specs_grep.py near    [KEY ...] [--out DIR]
  py -I scripts/analysis/paper_specs_grep.py missing [--out DIR] [--max-per-cell 60] [--show 3]
  py -I scripts/analysis/paper_specs_grep.py ctx KEY 'REGEX' [--before 2 --after 3] [-i]
  py -I scripts/analysis/paper_specs_grep.py grepnum KEY 41000
  py -I scripts/analysis/paper_specs_grep.py hits KEY [--category NAME ...]

Writes to $MTHESIS_EXP_ROOT/thesis_references/audit_2026-11-26/ unless --out is given.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config.paths import exp_root  # noqa: E402  (experiment archive, MTHESIS_EXP_ROOT)

REF = exp_root() / "thesis_references"
TEXT_DIR = REF / "text"
LIBRARY = REF / "library_index_2026-11-24.csv"
ROWS_JSON = REF / "paper_sensors_compute_2026-11-24.json"
DEFAULT_OUT = REF / "audit_2026-11-26"

csv.field_size_limit(10**9)

# --------------------------------------------------------------------------------------------------------------------
# Regex categories. Each one is deliberately wide: it covers the spellings used in papers (for example "8 x A100",
# "8×A100", "eight NVIDIA A100 GPUs", "8-GPU", "64 TPUv3 cores", "GPU-hours", "GPU hrs", "wall-clock", "3.5 days").
# A hit is a lead to read in context, not a value.
# --------------------------------------------------------------------------------------------------------------------
NUM_WORD = (r"(?:\d+(?:[.,]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|sixteen|twenty|"
            r"thirty(?:[- ]two)?|forty(?:[- ]eight)?|sixty(?:[- ]four)?|hundred|thousand)")
MULT = r"(?:\s*[x×*]\s*|\s*-\s*|\s+)"
NUM_UNIT = r"(?:[kKMGTBP]|k|m|g|t|b|p|thousand|million|billion|mil\.?|bn)"

CATEGORIES: dict[str, re.Pattern] = {
    "hardware": re.compile(
        r"\b(?:NVIDIA|Nvidia|nvidia|GeForce|RTX\s?\d{3,4}\s?(?:Ti|Super)?|GTX\s?\d{3,4}|Quadro|TITAN(?:\s?[XVRA])?|Titan\s?[XVRA]|"
        r"Tesla|A100|A800|A6000|A5000|A4000|A40|A30|A10G?|A10\b|H100|H800|H200|H20|H800|V100|P100|P40|K80|K40|T4|L4|L40S?|"
        r"B200|GB200|DGX|HGX|RTX\s?PRO|Pro\s?\d{4}|5090|4090|3090|3080|3070|2080|1080|"
        r"TPU\s?v?\d[a-z]?|TPUv\d[a-z]?|Cloud\s?TPU|Google\s?TPU|Ascend\s?\d+|Gaudi\d?|MI\d{3}X?|Radeon|"
        r"Xeon|EPYC|Ryzen|Intel\s?i\d|AMD|Apple\s?M\d|M[1-4]\s?(?:Pro|Max|Ultra)|Jetson|Orin|Xavier|"
        r"GPUs?|GPU-?(?:hours?|hrs?|days?|s)|accelerators?|CPU|CPUs?|cores?|chips?|workers?|nodes?|"
        r"graphics\s+cards?|video\s+cards?|compute\s+nodes?)\b"
    ),
    "hardware_count": re.compile(
        rf"\b{NUM_WORD}{MULT}(?:NVIDIA\s*)?(?:GPUs?|TPUs?|TPUv\d[a-z]?|A100|V100|H100|H800|H20|A800|RTX|Tesla|chips?|"
        rf"cores?|accelerators?|nodes?|cards?|P100|T4|A6000|A40|3090|4090)\b|"
        rf"\b(?:single|dual|quad|\d+)[- ]GPU\b|\b(?:GPUs?|TPUs?)\s*(?:=|:|\()\s*{NUM_WORD}\b", re.IGNORECASE
    ),
    "time": re.compile(
        rf"\b{NUM_WORD}\s*(?:[-–]|to|or)?\s*{NUM_WORD}?\s*(?:h|hrs?|hours?|days?|d|weeks?|minutes?|mins?|min|seconds?|"
        r"secs?|s)\b|"
        r"\b(?:wall[- ]?clock|training\s+(?:time|takes|took|cost|duration|required|requires|budget)|trained\s+for|"
        r"took\s+(?:about|around|roughly|approximately)?|GPU[- ]?hours?|GPU[- ]?days?|GPU[- ]?h\b|epoch\s+time|"
        r"per[- ](?:epoch|iteration|step)|time\s+per\s+(?:epoch|iteration|step)|days?\s+of\s+training|"
        r"hours?\s+of\s+(?:training|compute)|pre-?training\s+(?:time|took)|converge[sd]?\s+(?:in|after|within))\b",
        re.IGNORECASE,
    ),
    "flops": re.compile(
        rf"\b\d+(?:[.,]\d+)?\s*(?:{NUM_UNIT})?\s*(?:FLOPs?|FLOPS|FLOP/s|FLOPs/s|FLOP\b|GFLOPs?|GFLOPS|GFLOP/s|TFLOPs?|"
        r"TFLOPS|TFLOP/s|MFLOPs?|MFLOPS|PFLOPs?|PFLOPS|GMACs?|MMACs?|MACs?|MAC\b|MFLOP|GFLOP|TFLOP|PFLOP|GigaFLOPs?|"
        r"TeraFLOPs?|MegaFLOPs?|GigaFLOP|TeraFLOP)\b|"
        r"\b(?:FLOPs?|FLOPS|GFLOPs?|TFLOPs?|GMACs?|MACs?|multiply[- ]accumulate|floating[- ]point\s+operations?|"
        r"compute\s+(?:budget|cost|requirement|requirements|per\s+(?:frame|sample|inference)))\b",
        re.IGNORECASE,
    ),
    "latency": re.compile(
        r"\b\d+(?:[.,]\d+)?\s*(?:ms|msec|msecs|milliseconds?|µs|us|s/frame|sec/frame|s\s*per\s*frame|seconds?\s+per\s+"
        r"(?:frame|image|sample|step|scene|forward)|fps|FPS|frames?\s*(?:per|/)\s*(?:second|sec|s)|Hz|hertz|"
        r"Hz\b|hz\b)\b|"
        r"\b(?:latency|inference\s+(?:time|speed|runtime|cost)|run[- ]?time|throughput|real[- ]?time|frame\s+rate|"
        r"per[- ]frame|per[- ]step|forward\s+pass\s+(?:takes|time)|processing\s+time|wall[- ]?clock)\b",
        re.IGNORECASE,
    ),
    "params": re.compile(
        rf"\b\d+(?:[.,]\d+)?\s*(?:{NUM_UNIT})\s*(?:parameters?|params?|weights?|trainable)\b|"
        r"\b(?:parameters?|params?|trainable\s+parameters|model\s+size|number\s+of\s+(?:parameters|weights))\b|"
        r"\b\d+(?:[.,]\d+)?\s*(?:million|billion|thousand|M|B|K)\s*-?\s*(?:parameter|param)s?\b|"
        r"\b(?:\d+(?:[.,]\d+)?)\s*(?:M|B|K|k)\b(?=\s*(?:model|network|encoder|decoder|backbone|LLM|VLM|policy|parameters?))",
        re.IGNORECASE,
    ),
    "memory": re.compile(
        r"\b\d+(?:[.,]\d+)?\s*(?:GB|GiB|MB|MiB|TB|TiB|GBytes?|MBytes?|GByte|gigabytes?|megabytes?|terabytes?|G\b|M\b|T\b)|"
        r"\b(?:VRAM|GPU\s+memory|memory|RAM|host\s+memory|memory\s+footprint|peak\s+memory|memory\s+usage|out[- ]of[- ]memory|"
        r"OOM|memory[- ]bound|bytes|storage|disk)\b",
        re.IGNORECASE,
    ),
    "sensors": re.compile(
        r"\b(?:cameras?|camera[- ]?(?:only|based|rig|setup|views?|images?|inputs?|frames?)|RGB|monocular|stereo|"
        r"front[- ]facing|surround(?:[- ]view)?|fisheye|LiDARs?|LIDARs?|lidars?|laser(?:s|\s+scanner)?|beams?|point\s+clouds?|"
        r"radars?|RADARs?|IMU|GNSS|GPS|odometry|HD[- ]?maps?|high[- ]definition\s+maps?|BEV|bird'?s[- ]eye|"
        r"route|navigation\s+command|high[- ]level\s+command|waypoints?|ego[- ]?(?:state|speed|velocity|vehicle|pose)|"
        r"speedometer|speed\s+sensor|privileged|ground[- ]truth|oracle|depth|semantic\s+(?:segmentation|map)|"
        r"sensor[s]?|sensing|sensor\s+suite|input\s+(?:modalit|sensor)\w*)\b",
        re.IGNORECASE,
    ),
    "resolution": re.compile(
        r"\b\d{2,4}\s*(?:[x×]|by)\s*\d{2,4}\b|\b\d{2,4}\s*(?:px|pixels?)\b|\b(?:resolution|image\s+size|input\s+size)\b",
        re.IGNORECASE,
    ),
    "batch_epochs": re.compile(
        r"\b(?:batch(?:\s+size)?|mini[- ]?batch|epochs?|iterations?|updates?|steps?|global\s+batch|per[- ]gpu\s+batch)\b\s*"
        r"(?:of|=|:|size\s*(?:of|=|:))?\s*\d[\d,]*|"
        r"\b\d[\d,]*\s*(?:epochs?|iterations?|updates?|training\s+steps?|steps?)\b|"
        r"\b(?:batch\s+size|epochs)\b",
        re.IGNORECASE,
    ),
    "benchmark": re.compile(
        r"\b(?:driving\s+score|route\s+completion|infraction|Bench2Drive|B2D|CARLA|Leaderboard|nuScenes|L2\s+(?:error|distance)|"
        r"collision\s+rate|success\s+rate|DS|RC|mAP|ADE|FDE|open[- ]loop|closed[- ]loop|score)\b",
        re.IGNORECASE,
    ),
    "dataset": re.compile(
        r"\b(?:demonstrations?|episodes?|frames?|samples?|hours\s+of\s+(?:driving|data|video|footage)|"
        r"km\b|kilometers?|miles?|driving\s+data|dataset|data\s+set|trajector(?:y|ies)|scenarios?|routes?|"
        r"images?|videos?|tokens?)\b",
        re.IGNORECASE,
    ),
}

# Value-bearing patterns for the `missing` audit: a number with its unit, or a named hardware model. A word such as
# "memory" or "GPU" alone is not a value, so it is not enough to say a "not reported" cell may be wrong.
_NUM = r"(?:\d+(?:[.,]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|twelve|sixteen|thirty[- ]two|sixty[- ]four)"
_RANGE = rf"(?:\s*(?:[-–]|to|or)\s*{_NUM})?"
_GPU_MODEL = (r"NVIDIA|Tesla|GeForce|RTX\s?\d{3,4}|Quadro|TITAN|A100|A800|A6000|A5000|A4000|A40|A30|A10G?|H100|H800|H200|H20|"
              r"V100|P100|K80|T4|L4|L40S?|B200|GB200|TPUv?\d[a-z]?|TPU\s?v\d[a-z]?|Cloud\s?TPU|Ascend\s?\d+|Gaudi|MI\d{3}|"
              r"Xeon|EPYC|Ryzen|Jetson|Orin|Apple\s?M\d|M[1-4]\s?(?:Pro|Max|Ultra)|DGX|HGX|3090|4090|5090|2080|1080")
STRICT_FIELD: dict[str, re.Pattern] = {
    "train_time": re.compile(
        rf"\b{_NUM}{_RANGE}\s*(?:h|hrs?|hours?|days?|weeks?|minutes?|mins?|GPU[- ]?(?:hours?|hrs?|days?|h)|"
        rf"TPU[- ]?(?:hours?|days?|h)|core[- ]?(?:hours?|days?))\b|"
        r"\b(?:took|takes|trained\s+(?:for|in)|training\s+(?:time|took|takes|required|duration)\s*(?:of|was|is|:)?)\s*"
        rf"(?:about|around|roughly|approximately|~|≈|nearly|over|under)?\s*{_NUM}",
        re.IGNORECASE),
    "gpu_hours": re.compile(
        rf"\b{_NUM}{_RANGE}\s*(?:GPU|TPU|core|chip|accelerator)s?[- ]?(?:hours?|hrs?|h|days?|days)\b|"
        rf"\b(?:GPU|TPU)[- ]?(?:hours?|days?)\s*(?:of|:|=)?\s*{_NUM}|"
        rf"\b{_NUM}{_RANGE}\s*(?:hours?|hrs?|days?|h)\b(?=.{{0,40}}\b(?:GPUs?|TPUs?|A100|V100|H100|RTX|chips?|accelerators?)\b)",
        re.IGNORECASE),
    "memory_train": re.compile(rf"\b{_NUM}{_RANGE}\s*(?:GB|GiB|MB|MiB|TB|TiB|G\b|GBytes?|gigabytes?|megabytes?)\b|"
                               r"\b(?:VRAM|GPU\s+memory|memory\s+(?:of|usage|footprint|consumption|use|required|peak))\s*"
                               rf"(?:of|:|=|about|around|~|≈)?\s*{_NUM}", re.IGNORECASE),
    "memory_infer": re.compile(rf"\b{_NUM}{_RANGE}\s*(?:GB|GiB|MB|MiB|TB|TiB|G\b|GBytes?|gigabytes?|megabytes?)\b|"
                               r"\b(?:VRAM|GPU\s+memory|memory\s+(?:of|usage|footprint|consumption|use|required|peak))\s*"
                               rf"(?:of|:|=|about|around|~|≈)?\s*{_NUM}", re.IGNORECASE),
    "inference_latency": re.compile(
        rf"\b{_NUM}{_RANGE}\s*(?:ms|msec|milliseconds?|µs|us|s/frame|sec/frame|fps|FPS|frames?\s*(?:per|/)\s*(?:second|sec|s)|Hz|hz)\b|"
        rf"\b{_NUM}{_RANGE}\s*seconds?\s*per\s*(?:frame|image|sample|step|inference)\b|"
        rf"\b(?:latency|runtime|inference\s+time|frame\s+rate)\s*(?:of|:|=|is|was|about|around|~)?\s*{_NUM}",
        re.IGNORECASE),
    "inference_hardware": re.compile(rf"\b(?:{_GPU_MODEL})\b|\b{_NUM}\s*(?:x|×)?\s*(?:GPUs?|TPUs?|CPUs?|cores?)\b",
                                     re.IGNORECASE),
    "train_hardware": re.compile(rf"\b(?:{_GPU_MODEL})\b|\b{_NUM}\s*(?:x|×)?\s*(?:GPUs?|TPUs?|chips?|cores?|accelerators?)\b|"
                                 r"\b(?:single|dual|quad|\d+)[- ]GPU\b", re.IGNORECASE),
    "params": re.compile(
        rf"\b{_NUM}{_RANGE}\s*(?:[kKMBG]|k|M|B|mil\.?|bn|million|billion|thousand)\s*(?:-\s*)?(?:parameters?|params?)\b|"
        rf"\b{_NUM}\s*(?:parameters?|params?)\b|"
        rf"\b(?:parameters?|params?)\s*(?:of|:|=|about|around|~|≈|count|number)?\s*{_NUM}",
        re.IGNORECASE),
    "flops_per_inference": re.compile(
        rf"\b{_NUM}{_RANGE}\s*(?:[kKMGTP]|M|G|T|P|mega|giga|tera)?\s*(?:FLOPs?|FLOPS|GFLOPs?|TFLOPs?|MFLOPs?|GMACs?|MMACs?|MACs?|GFLOP|TFLOP|MFLOP)\b|"
        rf"\b(?:FLOPs?|GFLOPs?|TFLOPs?|GMACs?|MACs?)\s*(?:of|:|=|per|about|around|~|≈)?\s*{_NUM}",
        re.IGNORECASE),
    "cameras": re.compile(rf"\b{_NUM}\s*(?:RGB\s+|front\s+|surround\s+|forward\s+|monocular\s+|stereo\s+)?"
                          r"(?:cameras?|cams?|views?|images?\s+(?:views?|streams?))\b|"
                          r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:RGB\s+)?cameras?\b|"
                          r"\bcamera\s+rig\b", re.IGNORECASE),
    "input_resolution": re.compile(rf"\b{_NUM}\s*(?:[x×]|by)\s*{_NUM}\s*(?:px|pixels?)?\b|\b{_NUM}\s*(?:px|pixels?)\b",
                                   re.IGNORECASE),
    "lidar": re.compile(r"\b(?:LiDARs?|LIDARs?|lidars?|laser\s+scanner|\d+\s*(?:beams?|channels?|lasers?)|"
                        r"\d[\d,.]*\s*(?:points?|point\s+clouds?)\b|point\s+clouds?)", re.IGNORECASE),
    "radar": re.compile(r"\b(?:radars?|RADARs?|radar\s+(?:points?|returns?|data))\b", re.IGNORECASE),
    "map_route": re.compile(r"\b(?:HD\s+maps?|high[- ]definition\s+maps?|road\s+(?:map|network|graph)|route\s+(?:map|input|"
                            r"command|waypoints?|information)|navigation\s+(?:command|route|information)|GPS|GNSS|"
                            r"waypoints?|global\s+route)\b", re.IGNORECASE),
    "ego_state": re.compile(r"\b(?:speed|velocity|odometry|IMU|GPS|GNSS|steering\s+angle|ego[- ]?(?:state|speed|velocity|pose|"
                            r"vehicle\s+state)|measured\s+speed|speedometer|vehicle\s+(?:state|speed))\b", re.IGNORECASE),
    "privileged_inputs": re.compile(r"\b(?:privileged|ground[- ]truth\s+(?:state|position|object|annotation|label)s?|"
                                    r"oracle|expert\s+(?:policy|planner|agent|demonstrations?)|teacher\s+(?:model|policy))\b",
                                    re.IGNORECASE),
    "benchmark_score": re.compile(r"\b(?:driving\s+score|route\s+completion|success\s+rate|DS|RC|ADE|FDE|L2|mAP|"
                                  r"NDS|collision\s+rate|infraction\s+score|open[- ]loop\s+score)\s*(?:of|:|=|is|was|\()?\s*"
                                  rf"{_NUM}", re.IGNORECASE),
    "batch_epochs": re.compile(rf"\b(?:batch(?:\s+size)?|mini[- ]?batch|epochs?|iterations?|steps?|updates?)\s*(?:of|=|:|size\s*(?:of|=|:)?)?\s*"
                               rf"{_NUM}\b|\b{_NUM}\s*(?:epochs?|iterations?|training\s+steps?|steps?|updates?)\b",
                               re.IGNORECASE),
    "train_data": re.compile(rf"\b{_NUM}{_RANGE}\s*(?:[kKMB]|k|M|B|thousand|million|billion)?\s*(?:frames?|samples?|episodes?|"
                             r"demonstrations?|images?|clips?|hours?|km|kilometers?|miles?|tokens?|scenarios?|routes?|"
                             r"trajectories|sequences?|scenes?|rollouts?)\b", re.IGNORECASE),
}

NOT_REPORTED = re.compile(
    r"^\s*(?:not\s+(?:reported|stated|given|specified|provided|mentioned|available|in\s+the\s+paper|described)|"
    r"unknown|unclear|none\s+stated|no\s+(?:data|information)|missing)\b",
    re.IGNORECASE,
)
NOT_APPLICABLE = re.compile(r"^\s*n/?a\b", re.IGNORECASE)


# --------------------------------------------------------------------------------------------------------------------
# Normalisation for quote matching
# --------------------------------------------------------------------------------------------------------------------
def norm_loose(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u00ad", "")  # soft hyphen
    s = s.replace("\u00d7", "x")  # multiplication sign: "8\u00d7A100" and "8x A100" are the same quote
    s = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", s)  # hyphenated line break inside a word
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    s = re.sub(r"[\u2018\u2019\u201A\u2032`]", "'", s)
    s = re.sub(r"[\u201C\u201D\u201E\u2033]", '"', s)
    s = s.lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def norm_compact(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", norm_loose(s))


def quote_fragments(q: str) -> list[str]:
    parts = re.split(r"\.\.\.|…", q)
    return [p.strip(" .;,\"'") for p in parts if len(p.strip(" .;,\"'")) >= 12]


# --------------------------------------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------------------------------------
def load_library() -> dict[str, list[Path]]:
    by_key: dict[str, list[Path]] = defaultdict(list)
    with open(LIBRARY, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tf = (row.get("text_file") or "").strip()
            if not tf:
                continue
            p = Path(tf)
            if not p.is_absolute():
                p = TEXT_DIR / p.name
            by_key[row["key"]].append(p)
    # the uncited Bench2Drive leaderboard papers (added 2026-11-26): their text extractions, keyed as in the A89 table
    for stem, key in B2D_KEYS.items():
        t = B2D_TEXT_DIR / f"{stem}.txt"
        if t.exists() and t not in by_key[key]:
            by_key[key].append(t)
    return by_key


B2D_TEXT_DIR = REF / "bench2drive_leaderboard" / "papers" / "text"
B2D_KEYS = {
    "Liu_2025_GaussianFusion": "liu2025gaussianfusion", "Huang_2025_Pgs": "huang2025pgs",
    "Kong_2025_VlrDriver": "kong2025vlrdriver", "Li_2025_HydraNext": "li2025hydranext",
    "Arasteh_2024_ValidityLearning": "arasteh2024validity", "Guo_2025_iPad": "guo2025ipad",
    "Wolters_2025_SpaRCAD": "wolters2025sparcad", "Su_2024_DiFSD": "su2024difsd",
    "Liu_2025_XDriver": "liu2025xdriver", "Wang_2025_CogAD": "wang2025cogad",
    "Liu_2025_Ttog": "liu2025ttog", "Xia_2025_Sera": "xia2025sera",
}


def load_rows() -> list[dict]:
    # The JSON holds the same rows as the CSV, with "sources" as a list of {field, location, quote} objects
    # (the CSV flattens it into one pipe-separated string).
    with open(ROWS_JSON, encoding="utf-8") as fh:
        return json.load(fh)


_text_cache: dict[Path, list[str]] = {}


def read_lines(path: Path) -> list[str]:
    if path not in _text_cache:
        if not path.exists():
            _text_cache[path] = []
        else:
            _text_cache[path] = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return _text_cache[path]


def paper_texts(key: str, lib: dict[str, list[Path]]) -> list[Path]:
    return [p for p in lib.get(key, []) if p.exists()]


# --------------------------------------------------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------------------------------------------------
NUM_RE = re.compile(r"(?<![A-Za-z0-9.,])\d[\d,]*(?:\.\d+)?")
# "800x600", "1280 × 720": split the dimensions so both sides are numbers of their own (no stray "00" from "600")
DIM_RE = re.compile(r"(?<=\d)\s*[x×]\s*(?=\d)")
# a derived value written into a main column instead of the estimates column (rule: derived only in estimates)
DERIVED_RE = re.compile(r"\best\.|\bestimated\b|\bextrapolated\b", re.IGNORECASE)  # the markers the cells use; "approximately" is often the paper's own word


_SCALE_WORDS = {
    3: [r"k", r"K", r"\s?k", r"\s?thousand", r"\s?Thousand"],
    6: [r"M", r"m", r"\s?M", r"\s?million", r"\s?Million", r"\s?mil\.?"],
    9: [r"B", r"\s?B", r"bn", r"\s?billion", r"\s?Billion"],
}


def _spellings(value: float) -> list[str]:
    """Plain, comma-grouped, space-grouped and European-decimal spellings of one value (no scale)."""
    out = set()
    if value == int(value):
        n = int(value)
        out.update({str(n), f"{n:,}", f"{n:,}".replace(",", " "), f"{n:,}".replace(",", "."), f"{n:,}".replace(",", "'")})
    else:
        s = f"{value:.10f}".rstrip("0")
        out.update({s, s.replace(".", ","), s.replace(".", "·")})
        ip, fp = s.split(".")
        out.add(f"{int(ip):,}.{fp}")
    return sorted(out, key=len, reverse=True)


def number_variant_pattern(tok: str) -> re.Pattern:
    """A regex that matches tok written any way a paper plausibly writes it.

    Covers: the number as written; the same value times 10^3 / 10^6 / 10^9 (so 1.2M also matches 1,200,000 and 1200k);
    comma, space and dot grouping; European decimal comma; 'k' / 'M' / 'B' / 'thousand' / 'million' / 'billion';
    a trailing % or ± sign; scientific forms (4.1e4, 4.1 × 10^4, 4.1×10^4, 10^4 × 4.1).
    """
    value = float(tok.replace(",", ""))
    alts: set[str] = {re.escape(tok), re.escape(tok.replace(",", ""))}  # exactly as written (keeps "4.30")
    for k in (0, 3, 6, 9, -3):
        scaled = value * (10 ** k)
        if scaled <= 0:
            continue
        for sp in _spellings(round(scaled, 10)):
            alts.add(re.escape(sp))
        m = f"{scaled:.10e}".split("e")  # scientific forms: 4.1e4, 4.1 × 10^4, 4.1×10^4, 4.1·10^4
        mant, exp = m[0].rstrip("0").rstrip("."), int(m[1])
        if mant:
            for form in (f"{mant}e{exp}", f"{mant}×10^{exp}", f"{mant} × 10^{exp}", f"{mant} x 10^{exp}",
                         f"{mant}·10^{exp}", f"{mant}×10{exp}"):
                alts.add(re.escape(form))
    # suffix forms: the cell's magnitude written with k/M/B ("1.2" -> "1.2M") and the same value divided by the
    # power ("2000000" -> "2M"), each with the suffix spellings of that power
    for power in (3, 6, 9):
        for base_value in (value, value / (10 ** power)):
            if base_value <= 0:
                continue
            for sp in _spellings(round(base_value, 10)):
                for w in _SCALE_WORDS[power]:
                    alts.add(re.escape(sp) + w)
    # PDF extraction often splits a decimal point from its digits ("17 .5", "9575 .40"): allow spaces around the dot
    alts = {a.replace(r"\.", r"\s?\.\s?") for a in alts}
    body = "|".join(sorted(alts, key=len, reverse=True))
    return re.compile(rf"(?<![\d.,]){body}(?![\d]|[.,]\d)")


def numbers_in(s: str) -> set[str]:
    out = set()
    for m in NUM_RE.finditer(DIM_RE.sub(" ", s)):
        tok = m.group(0).replace(",", "").rstrip(".")
        if tok:
            out.add(tok)
    return out


def verify_row(row: dict, lib: dict[str, list[Path]]) -> list[dict]:
    key = row["key"]
    texts = paper_texts(key, lib)
    if not texts:
        return [{"key": key, "field": "*", "check": "no text", "result": "MISSING", "detail": "no text extraction"}]
    joined = "\n".join(line for p in texts for line in read_lines(p))
    loose = norm_loose(joined)
    compact = norm_compact(joined)
    findings: list[dict] = []

    sources = row.get("sources") or []
    if not sources:
        findings.append({"key": key, "field": "*", "check": "sources", "result": "NO_SOURCES", "detail": ""})
    for src in sources:
        q = src.get("quote", "")
        field = src.get("field", "")
        loc = src.get("location", "")
        frags = quote_fragments(q)
        if not frags:
            findings.append({"key": key, "field": field, "check": "quote", "result": "SHORT", "detail": loc})
            continue
        bad = [f for f in frags if norm_loose(f) not in loose and norm_compact(f) not in compact]
        if bad:
            findings.append({"key": key, "field": field, "check": "quote", "result": "NOT_FOUND",
                             "detail": f"{loc} | {bad[0][:160]}"})
        else:
            findings.append({"key": key, "field": field, "check": "quote", "result": "OK", "detail": loc})

    for field, val in row.items():
        if field in ("key", "triage", "verified", "open_issues", "sources", "notes", "estimates", "code_weights"):
            continue
        val = (val or "").strip()
        if not val or NOT_REPORTED.search(val) or NOT_APPLICABLE.search(val):
            continue
        m = DERIVED_RE.search(val)
        if m:
            findings.append({"key": key, "field": field, "check": "derived", "result": "IN_MAIN_COLUMN",
                             "detail": val[max(0, m.start() - 40): m.end() + 60]})
        nums = numbers_in(val)
        missing = sorted(n for n in nums if not number_variant_pattern(n).search(joined))
        if missing:
            findings.append({"key": key, "field": field, "check": "number", "result": "NOT_IN_TEXT",
                             "detail": ", ".join(missing)})
    return findings


def cmd_verify(args: argparse.Namespace) -> int:
    lib = load_library()
    rows = load_rows()
    if args.only_unverified:
        rows = [r for r in rows if r.get("verified", "").strip() == "not checked yet"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for row in rows:
        report.extend(verify_row(row, lib))
    path = out / "verify_report.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "field", "check", "result", "detail"])
        w.writeheader()
        w.writerows(report)
    counts = defaultdict(int)
    for r in report:
        counts[(r["check"], r["result"])] += 1
    print(f"rows checked: {len(rows)}  report: {path}")
    for (check, result), n in sorted(counts.items()):
        print(f"  {check:7s} {result:12s} {n}")
    flagged = sorted({r["key"] for r in report
                      if r["result"] in ("NOT_FOUND", "NOT_IN_TEXT", "MISSING", "IN_MAIN_COLUMN", "NO_SOURCES")})
    print(f"rows with at least one flag: {len(flagged)}")
    return 0


def cmd_near(args: argparse.Namespace) -> int:
    """For each quote that verify could not find: the closest window of the paper's text and its similarity.

    similarity >= 0.92 means the quote is in the paper with a formatting difference the normaliser missed (check it);
    lower means the wording differs (a paraphrase or a misquote; read the window and fix the cell).
    """
    import difflib

    lib = load_library()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    if args.keys:
        rows = [r for r in rows if r["key"] in set(args.keys)]
    report = []
    for row in rows:
        texts = paper_texts(row["key"], lib)
        if not texts:
            continue
        loose = norm_loose("\n".join(line for p in texts for line in read_lines(p)))
        for src in row.get("sources") or []:
            for frag in quote_fragments(src.get("quote", "")):
                nf = norm_loose(frag)
                if nf in loose or norm_compact(frag) in norm_compact(loose):
                    continue
                width = len(nf)
                best, best_pos = 0.0, 0
                step = max(1, width // 8)
                for pos in range(0, max(1, len(loose) - width + 1), step):
                    window = loose[pos:pos + width]
                    r = difflib.SequenceMatcher(None, nf, window, autojunk=False).ratio()
                    if r > best:
                        best, best_pos = r, pos
                # refine around the best coarse position
                for pos in range(max(0, best_pos - step), min(len(loose) - width + 1, best_pos + step) + 1):
                    window = loose[pos:pos + width]
                    r = difflib.SequenceMatcher(None, nf, window, autojunk=False).ratio()
                    if r > best:
                        best, best_pos = r, pos
                nearest = loose[best_pos:best_pos + width]
                report.append({"key": row["key"], "field": src.get("field", ""), "location": src.get("location", ""),
                               "similarity": f"{best:.3f}", "quote": frag, "nearest_in_text": nearest})
                print(f"{row['key']:30s} {src.get('field',''):18s} sim={best:.3f}  Q: {frag[:110]}")
                print(f"{'':52s}T: {nearest[:110]}")
    path = out / "near_report.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "field", "location", "similarity", "quote", "nearest_in_text"])
        w.writeheader()
        w.writerows(report)
    print(f"quotes not found: {len(report)}  report: {path}")
    return 0


# --------------------------------------------------------------------------------------------------------------------
# missing
# --------------------------------------------------------------------------------------------------------------------
def search_text(paths: list[Path], cats: list[str], max_hits: int) -> list[dict]:
    hits = []
    for p in paths:
        lines = read_lines(p)
        for cat in cats:
            rx = CATEGORIES[cat]
            n = 0
            for i, line in enumerate(lines, 1):
                for m in rx.finditer(line):
                    lo = max(0, m.start() - 90)
                    hi = min(len(line), m.end() + 90)
                    hits.append({"file": p.name, "line": i, "category": cat, "match": m.group(0),
                                 "context": line[lo:hi].strip()})
                    n += 1
                    break  # one hit per line per category is enough to point at the place
                if n >= max_hits:
                    break
    return hits


def search_strict(paths: list[Path], rx: re.Pattern, max_hits: int) -> list[dict]:
    hits = []
    for p in paths:
        for i, line in enumerate(read_lines(p), 1):
            m = rx.search(line)
            if m:
                lo, hi = max(0, m.start() - 90), min(len(line), m.end() + 90)
                hits.append({"file": p.name, "line": i, "match": m.group(0), "context": line[lo:hi].strip()})
                if len(hits) >= max_hits:
                    return hits
    return hits


def cmd_missing(args: argparse.Namespace) -> int:
    lib = load_library()
    rows = load_rows()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for row in rows:
        key = row["key"]
        paths = paper_texts(key, lib)
        for field, rx in STRICT_FIELD.items():
            val = (row.get(field) or "").strip()
            if not NOT_REPORTED.search(val):
                continue
            hits = search_strict(paths, rx, args.max_per_cell)
            report.append({"key": key, "field": field, "cell": val[:120], "n_hits": len(hits),
                           "examples": " || ".join(f"{h['file']}:{h['line']} [{h['match']}] {h['context']}"
                                                   for h in hits[: args.show])})
    path = out / "missing_hits.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "field", "cell", "n_hits", "examples"])
        w.writeheader()
        w.writerows(report)
    with_hits = [r for r in report if r["n_hits"] > 0]
    print(f"'not reported' cells: {len(report)}  with regex hits: {len(with_hits)}  report: {path}")
    per_field = defaultdict(lambda: [0, 0])
    for r in report:
        per_field[r["field"]][0] += 1
        per_field[r["field"]][1] += r["n_hits"] > 0
    for field, (n, h) in sorted(per_field.items(), key=lambda x: -x[1][1]):
        print(f"  {field:20s} cells {n:4d}  with hits {h:4d}")
    return 0


# --------------------------------------------------------------------------------------------------------------------
# hits
# --------------------------------------------------------------------------------------------------------------------
def cmd_hits(args: argparse.Namespace) -> int:
    lib = load_library()
    paths = paper_texts(args.key, lib)
    if not paths:
        print(f"no text extraction for {args.key}")
        return 1
    cats = args.category or list(CATEGORIES)
    for h in search_text(paths, cats, args.max_per_cell):
        print(f"{h['file']}:{h['line']} [{h['category']}] {h['match']!r}\n    {h['context']}")
    return 0


def cmd_grepnum(args: argparse.Namespace) -> int:
    """Every line of one paper's text where NUMBER appears in any spelling number_variant_pattern allows."""
    lib = load_library()
    paths = paper_texts(args.key, lib)
    if not paths:
        print(f"no text extraction for {args.key}")
        return 1
    rx = number_variant_pattern(args.number)
    n = 0
    for p in paths:
        for i, line in enumerate(read_lines(p), 1):
            for m in rx.finditer(line):
                lo, hi = max(0, m.start() - 100), min(len(line), m.end() + 60)
                print(f"{p.name}:{i}  {m.group(0)!r}\n    {line[lo:hi].strip()}")
                n += 1
    print(f"{n} match(es) for {args.number} in {args.key}")
    return 0


def cmd_ctx(args: argparse.Namespace) -> int:
    """Print the lines around a regex hit: ctx KEY PATTERN [--before N --after N]. Prints every match of PATTERN."""
    lib = load_library()
    paths = paper_texts(args.key, lib)
    if not paths:
        print(f"no text extraction for {args.key}")
        return 1
    rx = re.compile(args.pattern, re.IGNORECASE if args.ignore_case else 0)
    n = 0
    for p in paths:
        lines = read_lines(p)
        for i, line in enumerate(lines, 1):
            if rx.search(line):
                n += 1
                lo, hi = max(0, i - 1 - args.before), min(len(lines), i + args.after)
                print(f"--- {p.name}:{i}")
                for j in range(lo, hi):
                    mark = ">" if j == i - 1 else " "
                    print(f"{mark} {j + 1:6d}  {lines[j]}")
    print(f"{n} match(es)")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify")
    v.add_argument("--only-unverified", action="store_true")
    v.add_argument("--out", default=str(DEFAULT_OUT))
    v.set_defaults(fn=cmd_verify)

    m = sub.add_parser("missing")
    m.add_argument("--out", default=str(DEFAULT_OUT))
    m.add_argument("--max-per-cell", type=int, default=60)
    m.add_argument("--show", type=int, default=3)
    m.set_defaults(fn=cmd_missing)

    n = sub.add_parser("near")
    n.add_argument("keys", nargs="*", help="limit to these keys (default: all)")
    n.add_argument("--out", default=str(DEFAULT_OUT))
    n.set_defaults(fn=cmd_near)

    c = sub.add_parser("ctx", help="print the lines around every match of a regex in one paper")
    c.add_argument("key")
    c.add_argument("pattern")
    c.add_argument("--before", type=int, default=2)
    c.add_argument("--after", type=int, default=3)
    c.add_argument("-i", "--ignore-case", action="store_true")
    c.set_defaults(fn=cmd_ctx)

    g = sub.add_parser("grepnum")
    g.add_argument("key")
    g.add_argument("number", help="as written in the CSV, e.g. 41000 or 1.2")
    g.set_defaults(fn=cmd_grepnum)

    h = sub.add_parser("hits")
    h.add_argument("key")
    h.add_argument("--category", action="append", choices=sorted(CATEGORIES))
    h.add_argument("--max-per-cell", type=int, default=200)
    h.set_defaults(fn=cmd_hits)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
