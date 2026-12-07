"""Evaluate an independently reviewed subset, accounting for abstention."""
from collections import Counter


def evaluate(predictions, annotations):
    pred={int(r['part_id']):r['status'] for r in predictions}
    if len(pred)!=len(predictions):raise ValueError('Duplicate prediction IDs.')
    ids=[int(a['part_id']) for a in annotations]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate annotations.')
    confusion=Counter();n=decided=correct=tp=fp=fn=0
    for a in annotations:
        truth=a['status']
        if truth not in ('present','absent'):continue
        if int(a['part_id']) not in pred:raise ValueError('Annotation missing from predictions.')
        p=pred[int(a['part_id'])];n+=1;confusion[(truth,p)]+=1
        if p in ('present','absent'):
            decided+=1;correct+=p==truth
        tp+=truth=='absent' and p=='absent'
        fp+=truth=='present' and p=='absent'
        # Abstentions on true defects count against recall, avoiding inflated recall.
        fn+=truth=='absent' and p!='absent'
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    f1=2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else (0. if precision is not None and recall is not None else None)
    return {'reviewed_binary_count':n,'decided_count':decided,'coverage':decided/n if n else None,
            'selective_accuracy':correct/decided if decided else None,'overall_correct_fraction':correct/n if n else None,
            'absence_precision':precision,'absence_recall_including_abstentions':recall,'absence_f1':f1,
            'confusion':[{'truth':t,'prediction':p,'count':v} for (t,p),v in sorted(confusion.items())]}
