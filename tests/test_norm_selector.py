from index.norm_selector import local_rrf, one_per_part


def test_one_per_part_keeps_region_order_and_can_choose_later_sibling() -> None:
    a = "44FZ:test:art.42:ch.2"
    b = "44FZ:test:art.33:ch.1"
    pool = [a + ":p.1", b + ":p.1", a + ":p.2", a]
    assert one_per_part(pool, {norm_id: score for norm_id, score in zip(pool, [0.1, 0.2, 0.9, 0.3])}) == [
        a + ":p.2", b + ":p.1"]
    assert one_per_part(pool) == [a + ":p.1", b + ":p.1"]


def test_local_rrf_uses_only_within_part_ranks() -> None:
    a = "44FZ:test:art.42:ch.2"
    b = "44FZ:test:art.33:ch.1"
    pool = [a + ":p.1", b + ":p.1", a + ":p.2"]
    lexical = {pool[0]: 0.1, pool[1]: 100.0, pool[2]: 0.9}
    dense = {pool[0]: 0.2, pool[1]: 0.0, pool[2]: 0.8}
    assert one_per_part(pool, local_rrf(pool, [lexical, dense])) == [pool[2], pool[1]]
