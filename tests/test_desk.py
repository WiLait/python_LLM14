import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from assistant14 import read,load

class Checks(unittest.TestCase):
    def test_api(self):
        for tool,key,status in [("read_rule","d01","ok"),("read_rule","d33","denied"),("read_rule",["d01"],"invalid"),("delete","d01","forbidden")]:
            log=[]
            code,item=read(tool,key,"staff",log)
            self.assertEqual(status,code)
            self.assertEqual(bool(item),status=="ok")
            self.assertEqual(len(log),1)

    def test_cases(self):
        self.assertEqual(len({t["id"] for t in load("cases.jsonl")}),20)
