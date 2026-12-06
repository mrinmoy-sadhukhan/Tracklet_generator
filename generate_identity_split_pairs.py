#!/usr/bin/env python
"""
Generate leakage-free identity-level train/test tracklet pairs for TIGER.

Key difference from the original notebook:
    OLD:
        generate all pairs -> stratified pair-level 80/20 split
        (same PID can occur in both train and test)

    NEW:
        split PIDs first -> generate pairs independently inside each split
        (train PID intersection test PID == empty)

The pair dictionary keeps the same core keys expected by the existing
TrackletPairDataset:
    {
        "tracklet_a": <global index into tracklets list>,
        "tracklet_b": <global index into tracklets list>,
        "label": 0 or 1,
        ...
    }

Default input:
    tracklets_with_embeddings.pkl

Default outputs:
    identity_split_pairs/train_pairs_identity.pkl
    identity_split_pairs/test_pairs_identity.pkl
    identity_split_pairs/identity_split.json
    identity_split_pairs/summary.json
"""

import argparse
import json
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create identity-disjoint positive/negative tracklet pairs."
    )
    parser.add_argument(
        "--tracklets",
        default="tracklets_with_embeddings.pkl",
        help="Input pickle containing the tracklet list."
    )
    parser.add_argument(
        "--output-dir",
        default="identity_split_pairs",
        help="Directory for generated train/test pair files."
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.80,
        help="Fraction of UNIQUE identities assigned to training (default: 0.80)."
    )
    parser.add_argument(
        "--negative-ratio",
        type=float,
        default=1.0,
        help="Negative/positive ratio inside EACH split (default: 1.0 = balanced)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for identity splitting and negative sampling."
    )
    parser.add_argument(
        "--negative-cross-camera-only",
        action="store_true",
        help=(
            "If enabled, negative pairs must also come from different cameras. "
            "By default this is OFF to match the original notebook."
        )
    )
    return parser.parse_args()


def load_tracklets(path):
    with open(path, "rb") as f:
        tracklets = pickle.load(f)

    if not isinstance(tracklets, list):
        raise TypeError("Expected the tracklet pickle to contain a list.")

    required = {"pid", "camera"}
    for i, t in enumerate(tracklets):
        missing = required.difference(t.keys())
        if missing:
            raise KeyError(f"Tracklet {i} is missing required keys: {sorted(missing)}")

    return tracklets


def split_identities(tracklets, train_ratio, seed):
    """
    Split UNIQUE ground-truth PIDs before any pair is created.

    Note:
    The 80/20 ratio applies to identities, not pair counts. Pair counts do not
    have to be exactly 80/20 because different identities generate different
    numbers of tracklets and positive pairs.
    """
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("--train-ratio must be between 0 and 1.")

    pids = sorted({t["pid"] for t in tracklets}, key=lambda x: str(x))
    if len(pids) < 2:
        raise ValueError("At least two unique identities are required.")

    rng = random.Random(seed)
    rng.shuffle(pids)

    n_train = int(round(len(pids) * train_ratio))
    n_train = max(1, min(n_train, len(pids) - 1))

    train_pids = set(pids[:n_train])
    test_pids = set(pids[n_train:])

    assert train_pids.isdisjoint(test_pids)

    return train_pids, test_pids


def indices_for_pids(tracklets, allowed_pids):
    return [
        i for i, t in enumerate(tracklets)
        if t["pid"] in allowed_pids
    ]


def build_positive_pairs(tracklets, split_indices):
    """
    Positive = same PID AND different camera.

    This reproduces the positive-pair rule used in the original notebook,
    but only inside the current identity split.
    """
    by_pid_cam = defaultdict(lambda: defaultdict(list))

    for idx in split_indices:
        t = tracklets[idx]
        by_pid_cam[t["pid"]][t["camera"]].append(idx)

    pairs = []

    for pid, cam_groups in by_pid_cam.items():
        cameras = sorted(cam_groups.keys(), key=lambda x: str(x))

        # Cross-camera products only; never same-camera positives.
        for c1_pos in range(len(cameras)):
            c1 = cameras[c1_pos]
            ids1 = cam_groups[c1]

            for c2_pos in range(c1_pos + 1, len(cameras)):
                c2 = cameras[c2_pos]
                ids2 = cam_groups[c2]

                for i in ids1:
                    for j in ids2:
                        a, b = (i, j) if i < j else (j, i)
                        pairs.append({
                            "tracklet_a": a,
                            "tracklet_b": b,
                            "label": 1,
                            "pid_a": tracklets[a]["pid"],
                            "pid_b": tracklets[b]["pid"],
                            "camera_a": tracklets[a]["camera"],
                            "camera_b": tracklets[b]["camera"],
                        })

    return pairs


def valid_negative(tracklets, i, j, cross_camera_only):
    if i == j:
        return False

    t1 = tracklets[i]
    t2 = tracklets[j]

    if t1["pid"] == t2["pid"]:
        return False

    if cross_camera_only and t1["camera"] == t2["camera"]:
        return False

    return True


def build_negative_pairs(
    tracklets,
    split_indices,
    target_count,
    seed,
    cross_camera_only=False,
):
    """
    Sample UNIQUE negative pairs only from identities belonging to this split.

    The original notebook sampled random negatives without duplicate checking.
    Here duplicates are removed so the requested count is the count of unique
    training/evaluation examples.
    """
    if target_count <= 0:
        return []

    if len(split_indices) < 2:
        raise ValueError("Not enough tracklets to create negative pairs.")

    split_pids = {tracklets[i]["pid"] for i in split_indices}
    if len(split_pids) < 2:
        raise ValueError(
            "A split needs at least two distinct identities to create negatives."
        )

    rng = random.Random(seed)
    selected = set()
    negatives = []

    # For this dataset the valid-negative space is much larger than the target.
    # This bound also prevents an accidental infinite loop on a tiny dataset.
    max_attempts = max(10000, target_count * 100)
    attempts = 0

    while len(negatives) < target_count and attempts < max_attempts:
        attempts += 1

        i = rng.choice(split_indices)
        j = rng.choice(split_indices)

        if not valid_negative(tracklets, i, j, cross_camera_only):
            continue

        a, b = (i, j) if i < j else (j, i)
        key = (a, b)

        if key in selected:
            continue

        selected.add(key)

        negatives.append({
            "tracklet_a": a,
            "tracklet_b": b,
            "label": 0,
            "pid_a": tracklets[a]["pid"],
            "pid_b": tracklets[b]["pid"],
            "camera_a": tracklets[a]["camera"],
            "camera_b": tracklets[b]["camera"],
        })

    if len(negatives) != target_count:
        raise RuntimeError(
            f"Could create only {len(negatives):,} unique negative pairs "
            f"out of requested {target_count:,}. "
            "Reduce --negative-ratio or relax --negative-cross-camera-only."
        )

    return negatives


def verify_split_pairs(
    name,
    tracklets,
    pairs,
    allowed_pids,
    cross_camera_negatives=False,
):
    for n, p in enumerate(pairs):
        a = p["tracklet_a"]
        b = p["tracklet_b"]

        if not (0 <= a < len(tracklets) and 0 <= b < len(tracklets)):
            raise AssertionError(f"{name}: invalid tracklet index in pair {n}")

        t1 = tracklets[a]
        t2 = tracklets[b]

        if t1["pid"] not in allowed_pids or t2["pid"] not in allowed_pids:
            raise AssertionError(
                f"{name}: pair {n} contains PID outside its identity split."
            )

        if p["label"] == 1:
            if t1["pid"] != t2["pid"]:
                raise AssertionError(f"{name}: positive pair {n} has different PIDs.")
            if t1["camera"] == t2["camera"]:
                raise AssertionError(f"{name}: positive pair {n} is same-camera.")

        elif p["label"] == 0:
            if t1["pid"] == t2["pid"]:
                raise AssertionError(f"{name}: negative pair {n} has same PID.")
            if cross_camera_negatives and t1["camera"] == t2["camera"]:
                raise AssertionError(
                    f"{name}: negative pair {n} violates cross-camera-only mode."
                )
        else:
            raise AssertionError(f"{name}: pair {n} has invalid label {p['label']!r}")


def make_split(
    split_name,
    tracklets,
    allowed_pids,
    negative_ratio,
    seed,
    negative_cross_camera_only,
):
    split_indices = indices_for_pids(tracklets, allowed_pids)

    positive_pairs = build_positive_pairs(tracklets, split_indices)

    n_negative = int(round(len(positive_pairs) * negative_ratio))

    negative_pairs = build_negative_pairs(
        tracklets=tracklets,
        split_indices=split_indices,
        target_count=n_negative,
        seed=seed,
        cross_camera_only=negative_cross_camera_only,
    )

    pairs = positive_pairs + negative_pairs
    rng = random.Random(seed + 991)
    rng.shuffle(pairs)

    verify_split_pairs(
        split_name,
        tracklets,
        pairs,
        allowed_pids,
        cross_camera_negatives=negative_cross_camera_only,
    )

    positive_pids = {
        tracklets[p["tracklet_a"]]["pid"]
        for p in positive_pairs
    }

    cameras = {
        tracklets[i]["camera"]
        for i in split_indices
    }

    stats = {
        "identities": len(allowed_pids),
        "tracklets": len(split_indices),
        "cameras": len(cameras),
        "identities_with_positive_pairs": len(positive_pids),
        "positive_pairs": len(positive_pairs),
        "negative_pairs": len(negative_pairs),
        "total_pairs": len(pairs),
    }

    return pairs, stats


def print_stats(name, stats):
    print(f"\n{name.upper()}")
    print("-" * 52)
    print(f"Identities                  : {stats['identities']:,}")
    print(f"Tracklets                   : {stats['tracklets']:,}")
    print(f"Cameras represented         : {stats['cameras']:,}")
    print(
        "IDs with positive pairs     : "
        f"{stats['identities_with_positive_pairs']:,}"
    )
    print(f"Positive pairs              : {stats['positive_pairs']:,}")
    print(f"Negative pairs              : {stats['negative_pairs']:,}")
    print(f"TOTAL pairs                 : {stats['total_pairs']:,}")


def main():
    args = parse_args()

    tracklet_path = Path(args.tracklets)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("TIGER IDENTITY-LEVEL TRACKLET PAIR GENERATOR")
    print("=" * 72)

    tracklets = load_tracklets(tracklet_path)

    all_pid_counts = Counter(t["pid"] for t in tracklets)
    all_cam_counts = Counter(t["camera"] for t in tracklets)

    print(f"Input tracklets             : {len(tracklets):,}")
    print(f"Unique identities           : {len(all_pid_counts):,}")
    print(f"Cameras                     : {len(all_cam_counts):,}")
    print(f"Train identity ratio        : {args.train_ratio:.2%}")
    print(f"Negative/positive ratio     : {args.negative_ratio:.3f}")
    print(f"Random seed                 : {args.seed}")
    print(
        "Negative cross-camera only : "
        f"{args.negative_cross_camera_only}"
    )

    # ------------------------------------------------------------
    # CRITICAL LEAKAGE FIX:
    # split identities BEFORE generating any pair
    # ------------------------------------------------------------
    train_pids, test_pids = split_identities(
        tracklets,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    train_pairs, train_stats = make_split(
        split_name="train",
        tracklets=tracklets,
        allowed_pids=train_pids,
        negative_ratio=args.negative_ratio,
        seed=args.seed + 10,
        negative_cross_camera_only=args.negative_cross_camera_only,
    )

    test_pairs, test_stats = make_split(
        split_name="test",
        tracklets=tracklets,
        allowed_pids=test_pids,
        negative_ratio=args.negative_ratio,
        seed=args.seed + 20,
        negative_cross_camera_only=args.negative_cross_camera_only,
    )

    # Strong leakage check.
    overlap = train_pids.intersection(test_pids)
    if overlap:
        raise AssertionError(
            f"IDENTITY LEAKAGE DETECTED: {len(overlap)} PIDs overlap."
        )

    train_tracklet_indices = indices_for_pids(tracklets, train_pids)
    test_tracklet_indices = indices_for_pids(tracklets, test_pids)

    if set(train_tracklet_indices).intersection(test_tracklet_indices):
        raise AssertionError("Tracklet leakage detected between train and test.")

    print_stats("train", train_stats)
    print_stats("test", test_stats)

    total_pos = train_stats["positive_pairs"] + test_stats["positive_pairs"]
    total_neg = train_stats["negative_pairs"] + test_stats["negative_pairs"]
    total_pairs = train_stats["total_pairs"] + test_stats["total_pairs"]

    print("\nCOMBINED")
    print("-" * 52)
    print(f"Positive pairs              : {total_pos:,}")
    print(f"Negative pairs              : {total_neg:,}")
    print(f"TOTAL pairs                 : {total_pairs:,}")
    print(f"Train/Test PID overlap      : {len(overlap)}")
    print("Identity leakage            : NONE")

    # ------------------------------------------------------------
    # Save files
    # ------------------------------------------------------------
    train_pair_file = output_dir / "train_pairs_identity.pkl"
    test_pair_file = output_dir / "test_pairs_identity.pkl"

    with open(train_pair_file, "wb") as f:
        pickle.dump(train_pairs, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(test_pair_file, "wb") as f:
        pickle.dump(test_pairs, f, protocol=pickle.HIGHEST_PROTOCOL)

    identity_split = {
        "seed": args.seed,
        "train_ratio_requested": args.train_ratio,
        "train_pids": sorted(train_pids, key=lambda x: str(x)),
        "test_pids": sorted(test_pids, key=lambda x: str(x)),
        "train_tracklet_indices": train_tracklet_indices,
        "test_tracklet_indices": test_tracklet_indices,
    }

    with open(output_dir / "identity_split.json", "w", encoding="utf-8") as f:
        json.dump(identity_split, f, indent=2)

    summary = {
        "source_tracklet_file": str(tracklet_path),
        "source_tracklets": len(tracklets),
        "source_unique_identities": len(all_pid_counts),
        "train_ratio_requested": args.train_ratio,
        "negative_ratio": args.negative_ratio,
        "negative_cross_camera_only": args.negative_cross_camera_only,
        "seed": args.seed,
        "train": train_stats,
        "test": test_stats,
        "combined": {
            "positive_pairs": total_pos,
            "negative_pairs": total_neg,
            "total_pairs": total_pairs,
            "train_test_pid_overlap": len(overlap),
            "identity_leakage": False,
        },
    }

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved:")
    print(f"  {train_pair_file}")
    print(f"  {test_pair_file}")
    print(f"  {output_dir / 'identity_split.json'}")
    print(f"  {output_dir / 'summary.json'}")

    print("\nIMPORTANT:")
    print(
        "The 80/20 split is now an IDENTITY split. Therefore, train/test pair "
        "counts are not expected to be exactly 80/20."
    )
    print(
        "Each ground-truth PID belongs to exactly one split, so the same person "
        "cannot appear in both training and testing."
    )


if __name__ == "__main__":
    main()
