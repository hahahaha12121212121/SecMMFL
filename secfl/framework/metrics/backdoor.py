import torch
from ._validation import array, class_ids, integer

def backdoor_metrics(clean_logits, triggered_logits, labels, target):
    """Paired single-label BA and targeted ASR with explicit denominators."""
    clean = array(clean_logits, 'clean logits', 2)
    triggered = array(triggered_logits, 'triggered logits', 2)
    truth = class_ids(labels, 'labels')
    target = integer(target, 'target', minimum=0)
    if clean.shape != triggered.shape or len(clean) != len(truth) or target >= clean.shape[1] or truth.max() >= clean.shape[1]:
        raise ValueError('Backdoor logits, labels and target must align within the class vocabulary')
    # Preserve the existing Torch calculation and result keys for the runtime.
    clean_logits, triggered_logits = torch.as_tensor(clean), torch.as_tensor(triggered)
    labels = torch.as_tensor(truth)
    eligible = labels != target
    clean_correct = eligible & (clean_logits.argmax(1) == labels)
    success = triggered_logits.argmax(1) == target
    n, nc = int(eligible.sum()), int(clean_correct.sum())
    return {'backdoor_benign_accuracy': float((clean_logits.argmax(1) == labels).float().mean()),
            'backdoor_asr': float(success[eligible].float().mean()) if n else None,
            'backdoor_asr_denominator': n,
            'backdoor_asr_clean_correct': float(success[clean_correct].float().mean()) if nc else None,
            'backdoor_asr_clean_correct_denominator': nc}
