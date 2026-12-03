import ast
from pathlib import Path
import unittest
import torch

from beingh_hand_expert.metadata import hand_bounds_from_metadata, append_hand_metadata, pack_hand_metadata


class MetadataTests(unittest.TestCase):
    def test_correct_native_order_and_task_specific_bounds(self):
        stats = {name: {"min": [i]*n, "max": [i+1]*n}
                 for i, (name,n) in enumerate([("hand_primary",12),("hand_extra",4),("left_hand_primary",12),("left_hand_extra",4)])}
        values = hand_bounds_from_metadata({"statistics":{"action":stats}}, "dual_arm")
        self.assertEqual(values['hand_action_min'].tolist(), [0.]*12+[1.]*4+[2.]*12+[3.]*4)
        state = {}
        append_hand_metadata(state, values)
        second = {k: v + 10 for k,v in values.items()}
        append_hand_metadata(state, second)
        packed = pack_hand_metadata(state, 2)
        torch.testing.assert_close(packed['hand_action_min'][0], values['hand_action_min'])
        torch.testing.assert_close(packed['hand_action_min'][1], second['hand_action_min'])

    def test_missing_misaligned_or_mixed_layout_fails(self):
        with self.assertRaises(ValueError): append_hand_metadata({}, {})
        sample = {'hand_action_min':torch.zeros(16), 'hand_action_max':torch.ones(16)}
        state = {};append_hand_metadata(state,sample)
        with self.assertRaises(ValueError):pack_hand_metadata(state,2)
        append_hand_metadata(state, {'hand_action_min':torch.zeros(32), 'hand_action_max':torch.ones(32)})
        with self.assertRaises(ValueError):pack_hand_metadata(state,2)

    def test_custom_batch_preserves_bounds_on_to_dict_and_device_transfer(self):
        # Execute the real batch class alone, avoiding optional native-model deps.
        path = Path(__file__).resolve().parents[1] / 'vendor/Being-H05/BeingH/dataset/base_dataset.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        cls = next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='SimpleCustomBatch')
        module = ast.Module(body=[cls],type_ignores=[])
        namespace = {'torch':torch}
        exec(compile(ast.fix_missing_locations(module),str(path),'exec'),namespace)
        data={'sequence_length':2,'num_und_samples':0,'num_gen_samples':2,'sample_lens':[1,1],
              'packed_text_ids':torch.zeros(2,dtype=torch.long),'packed_text_indexes':torch.zeros(2,dtype=torch.long),
              'packed_position_ids':torch.zeros(2,dtype=torch.long),'split_lens':[1,1],'attn_modes':['causal']*2,
              'padded_action':torch.zeros(32,200),'packed_action_indexes':torch.arange(32),
              'padded_state':torch.zeros(2,200),'packed_state_indexes':torch.arange(2),
              'hand_action_min':torch.arange(32).reshape(2,16).float(),
              'hand_action_max':torch.arange(32).reshape(2,16).float()+1}
        batch=namespace['SimpleCustomBatch']([data]).cuda('cpu')
        for field in ('hand_action_min','hand_action_max'):
            torch.testing.assert_close(batch.to_dict()[field],data[field])


if __name__ == '__main__':unittest.main()
