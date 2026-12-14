"""A keyword in the fault's subject should outrank a contrast with a sibling."""
from web.build_site import bm25_payload


def test_subject_outweighs_comparison_without_new_terms():
    def entry(title, mechanism):
        return dict(id='example', name='example', category='example',
                    fields=dict(title=title, mechanism=mechanism, cause_behavior=title))

    docs = [entry('fp32 drift', '与 INF-1234 的 bf16 rounding 不同。'),
            entry('bf16 rounding', '与 INF-5678 的 fp32 drift 不同。')]
    index = bm25_payload(docs)
    assert index['dl'][0] == index['dl'][1]
    for word, subject in [('bf16', 1), ('fp32', 0)]:
        pairs = index['postings'][word]
        freq = dict(zip(pairs[::2], pairs[1::2]))
        assert freq[subject] > freq[1 - subject] > 0
