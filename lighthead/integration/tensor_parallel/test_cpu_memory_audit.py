import unittest
from types import SimpleNamespace as NS
from .memory_audit import active_blocks,summarize_remaining


class MemoryAuditTests(unittest.TestCase):
    def test_active_blocks_device_and_offsets(self):
        data={'segments':[dict(device=0,address=100,blocks=[
            dict(size=8,state='inactive'),
            dict(size=16,state='active_allocated',frames=[dict(name='cuBLAS workspace',filename='x.cpp',line=9)]),
            dict(size=32,state='active_pending_free'),
            dict(size=64,state='active_allocated',address=500)]),
            dict(device=1,address=1000,blocks=[dict(size=128,state='active_allocated')])]}
        active=active_blocks(data,NS(index=0))
        self.assertEqual(set(active),{108,500})
        self.assertEqual(active[108],(16,(('cuBLAS workspace','x.cpp',9),)))

    def test_remaining_groups_by_stack(self):
        frames=(('workspace','file',1),)
        rows=summarize_remaining({100:(8,())},{100:(8,()),200:(20,frames),300:(20,frames),400:(6,())})
        self.assertEqual(rows[0]['bytes'],40)
        self.assertEqual(rows[0]['blocks'],2)
        self.assertEqual(rows[0]['sizes'],{20:2})
        self.assertEqual(sum(r['bytes'] for r in rows),46)


if __name__=='__main__':unittest.main()
