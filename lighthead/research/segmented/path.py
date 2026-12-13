from lighthead.research.compact.path import CompactPath
class SegmentPath(CompactPath):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.audit_state=self.head.audit_state
