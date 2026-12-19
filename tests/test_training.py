"""Training smoke tests — verify components wire together correctly."""

import numpy as np
import torch
import pytest
from neural.network import Red7Net
from neural.encoder import OBS_DIM, ACTION_DIM
from training.replay_buffer import ReplayBuffer
from training.trainer import Trainer, compute_loss


def _dummy_examples(n=10):
    """Create n fake training examples."""
    from neural.encoder import legal_action_mask
    from game import new_game
    examples = []
    for i in range(n):
        state   = new_game(seed=i)
        pov     = state.current_player
        state_enc = np.zeros(OBS_DIM, dtype=np.float32)
        mask    = legal_action_mask(state, pov)
        policy  = np.zeros(ACTION_DIM, dtype=np.float32)
        legal_indices = np.where(mask)[0]
        if len(legal_indices) > 0:
            policy[legal_indices] = 1.0 / len(legal_indices)
        value = np.float32(1.0 if i % 2 == 0 else -1.0)
        examples.append((state_enc, policy, value, mask))
    return examples


def test_replay_buffer_add_sample():
    buf = ReplayBuffer(max_size=100)
    buf.add(_dummy_examples(20))
    assert len(buf) == 20
    states, policies, values, masks = buf.sample(8)
    assert states.shape   == (8, OBS_DIM)
    assert policies.shape == (8, ACTION_DIM)
    assert values.shape   == (8,)
    assert masks.shape    == (8, ACTION_DIM)


def test_network_forward_pass():
    net = Red7Net()
    x   = torch.zeros(4, OBS_DIM)
    policy_logits, value = net(x)
    assert policy_logits.shape == (4, ACTION_DIM)
    assert value.shape         == (4, 1)


def test_compute_loss_runs():
    net = Red7Net()
    x   = torch.zeros(4, OBS_DIM)
    policy_logits, value = net(x)
    policy_targets = torch.ones(4, ACTION_DIM) / ACTION_DIM
    value_targets  = torch.zeros(4)
    mask           = torch.ones(4, ACTION_DIM, dtype=torch.bool)
    loss, pl, vl   = compute_loss(policy_logits, value, policy_targets,
                                   value_targets, mask)
    assert loss.item() > 0
    assert not torch.isnan(loss)


def test_trainer_step():
    """Trainer.train_step() runs when buffer has enough data."""
    net       = Red7Net()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf       = ReplayBuffer(max_size=1000)
    buf.add(_dummy_examples(300))

    trainer = Trainer(net, optimizer, scheduler=None, replay_buffer=buf,
                      batch_size=32, log_dir='/tmp/test_logs',
                      checkpoint_dir='/tmp/test_ckpts')
    metrics = trainer.train_step()
    assert 'loss' in metrics
    assert metrics['loss'] > 0
    trainer.close()


def test_checkpoint_save_load(tmp_path):
    net       = Red7Net()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf       = ReplayBuffer()
    buf.add(_dummy_examples(300))

    trainer = Trainer(net, optimizer, scheduler=None, replay_buffer=buf,
                      batch_size=32,
                      log_dir=str(tmp_path / 'logs'),
                      checkpoint_dir=str(tmp_path / 'ckpts'))
    trainer.train_step()
    path = trainer.save_checkpoint('test')
    trainer.close()

    # Reload
    net2      = Red7Net()
    optimizer2 = torch.optim.Adam(net2.parameters(), lr=1e-3)
    trainer2  = Trainer(net2, optimizer2, scheduler=None, replay_buffer=buf,
                        batch_size=32,
                        log_dir=str(tmp_path / 'logs'),
                        checkpoint_dir=str(tmp_path / 'ckpts'))
    trainer2.load_checkpoint(path)
    assert trainer2.step_count == trainer.step_count
    trainer2.close()
