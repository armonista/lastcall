"""Run with python -m unittest -v. No model service or network needed."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import api
import collect
import dqn
import policy
import train


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_data = policy.load_run()
        cls.rows = cls.run_data["cases"]
        cls.net = cls.run_data["net"]

    def test_corpus(self):
        full = [json.loads(x) for x in (policy.ROOT/"data"/"answers.jsonl").read_text(encoding="utf8").splitlines()]
        train.audit(full)
        self.assertEqual(len(full), sum([self.run_data["training"], self.run_data["validation"]["n"], len(self.rows)]))
        self.assertEqual([r["id"] for r in full[-len(self.rows):]], [r["id"] for r in self.rows])
        for r in full:
            self.assertEqual(r["digest"], self.run_data["digest"])
            if r["pick"] in list(collect.LETTERS):
                self.assertAlmostEqual(r["confidence"],r["probs"][collect.LETTERS.index(r["pick"])],7)

    def test_no_label_leakage(self):
        for r in self.rows:
            hidden = {k:v for k,v in r.items() if k not in {"proof","gold","risk","id"}}
            self.assertAlmostEqual(policy.error_risk(hidden,self.run_data["model"]), r["risk"])

    def test_known_answers(self):
        r = collect.puzzle(0)
        self.assertEqual(r["choices"][collect.LETTERS.index(r["gold"])],"42")
        r = collect.puzzle(1)
        self.assertEqual(r["choices"][collect.LETTERS.index(r["gold"])],"Asha")

    def test_never_overspend(self):
        for b in range(6):
            for i in range(0, len(self.rows), 10):
                group = self.rows[i:i+10]
                decisions = policy.game(group,self.net,b)
                self.assertEqual(sum(x["spend"] for x in decisions), b)
                self.assertTrue(all(x["budget"]>=0 for x in decisions))

    def test_cannot_see_next_answer(self):
        game = self.rows[:10]
        self.assertEqual(policy.game(game,self.net)[:3],policy.game(game[:3]+game[3:][::-1],self.net)[:3])

    def test_exact_dp(self):
        table = policy.opportunity_table([0.,1.])
        self.assertEqual(table[2][1],.75)
        self.assertEqual(table[2][2],1.)
        self.assertEqual(table[5][0],0.)

    def test_bellman_selection_and_terminal(self):
        # Choosing with the target would return 9, double Q must select 4.
        online = np.array([[8.,2.]]*3)
        frozen = np.array([[4.,9.]]*3)
        out = dqn.bellman(online,frozen,np.array([0.,1.,0.]),[False,True,False],[False,False,True])
        np.testing.assert_allclose(out,[4.,1.,9.])

    def test_huber_gradient_by_finite_difference(self):
        rng = np.random.default_rng(117)
        w = dqn.init(rng)
        x = rng.normal(size=(13,5))
        a = rng.integers(0,2,13)
        y = rng.normal(size=13)*2
        loss, grads = dqn.gradients(w,x,a,y)
        self.assertGreater(loss,0)
        eps = 1e-6
        for p,g in zip(w,grads):
            delta = rng.normal(size=p.shape)
            p += eps*delta
            hi = dqn.gradients(w,x,a,y)[0]
            p -= 2*eps*delta
            lo = dqn.gradients(w,x,a,y)[0]
            p += eps*delta
            self.assertAlmostEqual(np.sum(delta*g),(hi-lo)/(2*eps),places=6)

    def test_export_matches_forward(self):
        w = dqn.init(np.random.default_rng(23))
        item = np.array(policy.state(.62,6,2))
        np.testing.assert_allclose(policy.values(dqn.export(w),item),dqn.forward(w,item)[0])
        np.testing.assert_allclose(dqn.encode(np.array([.62]),np.array([6]),np.array([2]))[0],item)

    def test_saved_bellman_examples(self):
        snapshots = self.run_data["history"]["snapshots"]
        self.assertGreaterEqual(len(snapshots),2)
        for snap in snapshots:
            action = np.argmax(snap["online"])
            self.assertAlmostEqual(snap["y"], snap["reward"]+snap["target"][action])

    def test_recompute_benchmark(self):
        val = train.evaluate(self.rows,self.run_data)
        for b,r in val["budgets"].items():
            self.assertAlmostEqual(r["dqn"],self.run_data["test"]["budgets"][b]["dqn"])
            self.assertLessEqual(max(r[k] for k in ["confidence","dp","dqn","random"]),r["oracle"]+1e-8)

    def test_api(self):
        client = TestClient(api.app)
        self.assertEqual(client.get("/").status_code,200)
        self.assertEqual(client.get("/api/health").json()["games"],len(self.rows)//10)
        self.assertEqual(client.post("/api/replay",json={"game":1}).json()["checks"],3)
        self.assertEqual(client.post("/api/replay",json={"game":1000000}).status_code,422)
        self.assertEqual(client.post("/api/decision",json={"risk":.5,"remaining":5,"checks":-1}).status_code,422)
        self.assertEqual(client.post("/api/decision",json={"risk":.9,"remaining":1,"checks":0}).json()["decision"],"trust")
        with patch("collect.ask",side_effect=OSError):
            self.assertEqual(client.post("/api/live").status_code,503)


if __name__ == "__main__":
    unittest.main()
