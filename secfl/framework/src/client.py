import time
import torch
from algorithms.base import ClientUpdate
from metrics import loss_fn
from src.lifecycle import HookContext

def train_local(model, global_state, split, indices, config, attack, malicious, round_id, cid, security=None):
    model.load_state_dict(global_state)
    if security:
        security.reset_costs()
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=config['lr'])
    generator = torch.Generator().manual_seed(config['seed'] + 100000 * round_id + cid)
    attack_generator = torch.Generator().manual_seed(config['seed'] + 100000 * round_id + cid + 50000000)
    defense_generator = torch.Generator().manual_seed(config['seed'] + 100000 * round_id + cid + 70000000)
    x, y = split
    local_indices = torch.as_tensor(indices, dtype=torch.long)
    attack_seconds, poisoned, steps, seen = 0., 0, 0, 0
    start = time.perf_counter()
    for _ in range(config['local_epochs']):
        order = local_indices[torch.randperm(len(indices), generator=generator)]
        for ix in order.split(config['batch_size']):
            batch, labels = {k: v[ix] for k, v in x.items()}, y[ix]
            if malicious:
                t = time.perf_counter()
                batch, labels, n = attack.poison_batch(batch, labels, attack_generator)
                attack_seconds += time.perf_counter() - t
                poisoned += n
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch), labels)
            context = HookContext(round_id, cid, steps + 1)
            if security:
                loss = security.transform_loss(loss, model, batch, labels, context, malicious)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite client loss')
            loss.backward()
            if security:
                security.process_gradients(model, context, attack_generator, defense_generator, malicious)
            optimizer.step()
            steps += 1
            seen += len(ix)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    update = ClientUpdate(cid, len(indices), state)
    if security:
        update = security.transform_message(update, global_state, HookContext(round_id, cid, steps), malicious)
        attack_seconds += security.attack_seconds
    elif malicious:
        t = time.perf_counter()
        state = attack.transform_update(state, global_state)
        update.state = state
        attack_seconds += time.perf_counter() - t
    seconds = time.perf_counter() - start
    defense_seconds = security.defense_seconds if security else 0.0
    return update, {
        'client_seconds': seconds, 'client_train_seconds': seconds - attack_seconds - defense_seconds,
        'defense_seconds': defense_seconds,
        'attack_seconds': attack_seconds, 'poisoned_examples_seen': poisoned,
        'optimizer_steps': steps, 'train_examples_seen': seen,
        'client_train_flops': None, 'attack_flops': None,
    }
