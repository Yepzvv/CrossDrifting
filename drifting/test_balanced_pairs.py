"""Check full pair coverage and replay for balanced NICO++ sampling."""

from collections import Counter

from finetune_nicopp import BalancedPairSampler


def main():
    groups = {(label, scene): [f"{label}_{scene}_{index}" for index in range(9)]
              for label in range(20) for scene in range(5)}
    sampler = BalancedPairSampler(groups, 59)
    replay = BalancedPairSampler(groups, 59)
    passes = []
    for _ in range(100):
        labels, scenes, paths = sampler.sample(2, 8)
        other_labels, other_scenes, other_paths = replay.sample(2, 8)
        assert (labels == other_labels).all() and (scenes == other_scenes).all()
        assert paths == other_paths
        passes.extend(zip(labels.tolist(), scenes.tolist()))
    expected = Counter({pair: 1 for pair in groups})
    assert Counter(passes[:100]) == expected
    assert Counter(passes[100:]) == expected
    print("Balanced sampler covered every class-scene pair once per 50 steps and replayed exactly.")


if __name__ == "__main__":
    main()
