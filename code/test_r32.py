import gzip, json, unittest
from audit_r32 import ROOT, read_window, study
from r32_select import select
from r32_sensitivity import analyze

class TestFollowup(unittest.TestCase):
    def setUp(self):
        with gzip.open(ROOT/'traces_r32/lat_t4_yolo11n_seg_83_matched.json.gz') as f:
            self.t=json.load(f)

    def verify(self):
        return read_window(self.t,'yolo11n_seg','lat_t4','matched',83,self.t['position'])

    def test_exact_gate(self):
        self.assertGreater(self.verify()['predict_requested'],0)
        c=next(x for x in self.t['gate_counts'] if x[0]=='0' and x[1]=='predict')
        c[2]='predict'
        with self.assertRaisesRegex(ValueError,'intervention'):
            self.verify()

    def test_wrong_owner(self):
        self.t['tenant']['uid']=self.t['service_uid']
        with self.assertRaisesRegex(ValueError,'owner'):
            self.verify()

    def test_gap_in_frame_log(self):
        self.t['raw']['releases'].pop(99)
        self.t['raw']['lat'].pop(99)
        with self.assertRaisesRegex(ValueError,'release'):
            self.verify()

    def test_missing_telemetry(self):
        del self.t['telemetry'][1]['clk_cap']
        with self.assertRaisesRegex(ValueError,'telemetry'):
            self.verify()

    def test_incomplete_drain(self):
        self.t['records'].pop()
        with self.assertRaisesRegex(ValueError,'request'):
            self.verify()

    def test_selection_and_phases(self):
        self.assertEqual(select(),json.loads((ROOT/'results/r32_choices.json').read_text()))
        self.assertEqual(analyze(),json.loads((ROOT/'results/r32_sensitivity.json').read_text()))

    def test_both_studies(self):
        saved=json.loads((ROOT/'results/r32_audit.json').read_text())
        for s in ('gate','transfer'):
            with self.subTest(s=s):
                d=study(s=='transfer')
                self.assertEqual(d,saved[s])
                self.assertEqual(d['stats']['different'],0)
                self.assertEqual(d['stats']['throttle']+d['stats']['clk_cap'],0)

if __name__=='__main__':
    unittest.main()
