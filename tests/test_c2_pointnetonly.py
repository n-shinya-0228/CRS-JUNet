import ast
import inspect
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.optim.lr_scheduler import SequentialLR, CosineAnnealingLR, LambdaLR
import yaml

import train_pointnet_c2_pnonly as entry
import trainer_C2_PointNetOnly as recipe
from eval_c2_pointnetonly_soft import SoftInference, ALPHA_TABLE, build_alpha_maps, load_best
from lib.models.SJNet3_C2_PointNetOnly import SJNet3_C2_PointNetOnly, PointNetLocal3
from lib.models.SJNet3_PointNet import RingConv2d, SJNet3_PointNet


def historical(path, ref="396385a5051d3358b9d4c471268ca8be4e09ff3d"):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], text=True, cwd=entry.ROOT)


def definitions(source, names, scope):
    nodes = [n for n in ast.parse(source).body if getattr(n, "name", None) in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<historical reference>", "exec"), scope)


def setUpModule():
    torch.set_num_threads(2)


class Architecture(unittest.TestCase):
    def test_real_c2_modules_and_common_trunk(self):
        scope = dict(nn=nn, torch=torch, F=torch.nn.functional, SJNet3_PointNet=SJNet3_PointNet,
                     RingConv2d=RingConv2d)
        definitions(historical("lib/models/SJNet3_PointNet_Gated.py"), {"SJNet3_PointNet_Gated"}, scope)
        original = historical("lib/models/SJNet3_PointNet_Gated_Local3.py")
        definitions(original, {"PointNetLocal3", "SJNet3_PointNet_Gated_Local3"}, scope)
        h = scope["SJNet3_PointNet_Gated_Local3"](drop=.3)
        p = SJNet3_C2_PointNetOnly()
        self.assertEqual(sum(v.numel() for v in h.parameters()), 28876586)
        self.assertEqual(sum(v.numel() for v in p.parameters()), 28869002)
        self.assertFalse(hasattr(p, "hand_stem") or hasattr(p, "point_gate"))
        names = lambda m: {k: tuple(v.shape) for k,v in m.named_parameters()}
        common = {k:v for k,v in names(h).items() if not k.startswith(("hand_stem.", "point_gate."))}
        self.assertEqual(common.keys(), names(p).keys())
        self.assertEqual([k for k,v in names(p).items() if common[k] != v], ["stem_feat.0.conv.weight"])
        old_forward = original.split("        g = torch.tanh", 1)[1].strip()
        new_forward = inspect.getsource(p._forward_alpha).split("        g = torch.tanh", 1)[1].strip()
        self.assertEqual(old_forward, new_forward)
        p.point_context.load_state_dict(h.point_context.state_dict(), strict=True)
        x = torch.randn(2, 16, 32, 40)
        torch.testing.assert_close(p.point_context(x), h.point_context(x), rtol=0, atol=0)
        self.assertIs(type(p.point_context.local[0]), RingConv2d)
        self.assertEqual((p.point_context.local[0].pad_w, p.point_context.local[0].pad_h), (1, 1))

    def test_masks_heads_and_single_pass(self):
        model = SJNet3_C2_PointNetOnly().eval()
        x = torch.randn(1,17,32,320)
        x[:,16:17] = (torch.rand_like(x[:,16:17]) > .65).float()
        x[:,:16] *= x[:,16:17]
        captured = []
        handle = model.stem_feat.register_forward_pre_hook(lambda _,args: captured.append(args[0].detach()))
        with torch.no_grad():
            heads = model(x)
            base = model.point_stem(x[:,:16])
            mask = x[:,16:17]
            torch.testing.assert_close(captured[-1], model.point_context(base), rtol=0, atol=0)
            self.assertEqual((x[:,:16]*(1-mask)).abs().max().item(), 0)
            self.assertGreater((captured[-1]*(1-mask)).abs().max().item(), 0)
            self.assertEqual(set(heads), {"logits", "aux2", "aux4", "aux8", "boundary"})
            for key,out in heads.items():
                self.assertEqual(tuple(out.shape), (1,1 if key=="boundary" else 20,32,320))
                self.assertTrue(out.isfinite().all())
        self.assertEqual(len(captured), 1)
        handle.remove()
        with self.assertRaises(ValueError):
            model(torch.zeros(1,24,32,320))

    def test_soft_matches_lab_lookup_and_two_forwards(self):
        lab = historical("lib/models/SJNet3_PointNet_Gated_Local3_ClassAlpha.py", "3142b59e")
        tree = ast.parse(lab)
        table = next(n.value for n in tree.body if isinstance(n,ast.Assign) and n.targets[0].id=="ALPHA_TABLE")
        self.assertEqual(ALPHA_TABLE, ast.literal_eval(table))
        scope = dict(torch=torch, ALPHA_TABLE=ALPHA_TABLE)
        definitions(lab, {"build_alpha_maps"}, scope)
        model = SJNet3_C2_PointNetOnly().eval()
        x = torch.randn(1,17,32,320)
        x[:,16:17] = (torch.rand_like(x[:,16:17])>.5).float()
        logits = model.inference_alpha(x,1.2)["logits"]
        soft = scope["build_alpha_maps"](logits,x[:,16:17])[1]
        self.assertTrue(torch.equal(soft,build_alpha_maps(logits,x[:,16:17])[1]))
        self.assertTrue((soft[x[:,16:17]==0]==1.2).all())
        expected = model.inference_alpha(x,soft)
        calls = []
        hook = model.final_logits.register_forward_hook(lambda *_: calls.append(True))
        actual = SoftInference(model)(x)
        hook.remove()
        self.assertEqual(len(calls), 2)
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)


class Recipe(unittest.TestCase):
    def test_bundled_configs_match_historical_sources(self):
        for name in ("config/arch/sjnet_pointnet_gated_local3_stablelr.yaml", "config/labels/semantic-kitti.yaml"):
            bundled = entry.HISTORICAL_CONFIGS / Path(name).name
            self.assertEqual(bundled.read_text(), historical(name))

    def test_home_pc_formal_cli_uses_historical_recipe(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "pnonly"
            argv = ["train_pointnet_c2_pnonly.py", "--dataset", "SemanticKitti", "--log", str(output)]
            with patch.object(entry, "REFERENCE", Path(temp) / "absent"), patch.object(entry.sys, "argv", argv), \
                    patch.object(entry, "Trainer") as trainer, patch.object(entry, "logger") as log:
                entry.main()
            trainer.return_value.train.assert_called_once_with()
            self.assertIn("396385a5", log.info.call_args.args[1])
            self.assertEqual(json.loads((output / "command.json").read_text()), argv)

    def test_batch2_scratch_cli_changes_only_batch_size(self):
        arch = yaml.safe_load(entry.ARCH.read_text())
        self.assertEqual(arch["train"]["batch_size"], 3)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "bs2"
            argv = ["train_pointnet_c2_pnonly.py", "--dataset", "SemanticKitti",
                    "--batch-size", "2", "--log", str(output)]
            with patch.object(entry, "REFERENCE", Path(temp) / "absent"), patch.object(entry.sys, "argv", argv), \
                    patch.object(entry, "Trainer") as trainer, patch.object(entry, "logger") as log:
                entry.main()
            arch["train"]["batch_size"] = 2
            self.assertEqual(yaml.safe_load((output / "arch_cfg.yaml").read_text()), arch)
            trainer.assert_called_once_with(arch, yaml.safe_load(entry.LABELS.read_text()),
                                            "SemanticKitti", str(output), log)
            trainer.return_value.train.assert_called_once_with()

    def test_reference_selection_and_mismatches(self):
        arch = yaml.safe_load(entry.ARCH.read_text())
        data = yaml.safe_load(entry.LABELS.read_text())
        with tempfile.TemporaryDirectory() as temp:
            ref = Path(temp) / "lab"
            with patch.object(entry, "REFERENCE", ref):
                with self.assertRaises(FileNotFoundError):
                    entry.verify_run_recipe(arch, data, ref)
                with self.assertRaises(ValueError):
                    entry.verify_run_recipe(arch, dict(data, split={}))
                with self.assertRaises(ValueError):
                    entry.verify_run_recipe(dict(arch, train=dict(arch["train"], batch_size=2)), data)
                ref.mkdir()
                with self.assertRaises(FileNotFoundError):
                    entry.verify_run_recipe(arch, data)
                (ref/"arch_cfg.yaml").write_text(historical("config/arch/sjnet_pointnet_gated_local3_stablelr.yaml"))
                (ref/"data_cfg.yaml").write_text(yaml.safe_dump(data))
                self.assertIn(str(ref), entry.verify_run_recipe(arch, data))
                (ref/"data_cfg.yaml").write_text("{}")
                with self.assertRaises(ValueError):
                    entry.verify_run_recipe(arch, data)

    def test_resume_latest_restores_training_state(self):
        def tiny_trainer(log):
            t = recipe.Trainer.__new__(recipe.Trainer)
            t.ARCH = yaml.safe_load(entry.ARCH.read_text())
            t.DATA, t.context_mask, t.log, t.logger = {}, "c2", log, Mock()
            t.model, t.ema_model, t.use_ema = nn.Linear(2, 1), nn.Linear(2, 1), True
            t.optimizer = torch.optim.AdamW(t.model.parameters(), lr=.002)
            t.scheduler = recipe.build_scheduler(t.optimizer, t.ARCH["train"])
            t.scaler = torch.amp.GradScaler("cpu")
            t.early_stopping = recipe.EarlyStopping()
            return t

        with tempfile.TemporaryDirectory() as log:
            a = tiny_trainer(log)
            a.scaler.scale(a.model(torch.ones(1, 2)).sum()).backward()
            a.scaler.step(a.optimizer)
            a.scaler.update()
            a.scheduler.step()
            a.best_val_epoch = 0
            a.early_stopping.update(.45, 0)
            a._save_checkpoint(0, .5, .45)
            b = tiny_trainer(log)
            b.resume_latest()
            self.assertEqual((b.start_epoch, b.best_val_epoch, b.best_train_iou, b.best_val_iou),
                             (1, 0, .5, .45))
            for name in ("model", "ema_model", "optimizer", "scheduler", "scaler", "early_stopping"):
                torch.testing.assert_close(getattr(a, name).state_dict(), getattr(b, name).state_dict())
            b.ARCH["train"]["batch_size"] = 2
            with self.assertRaises(ValueError):
                b.resume_latest()

    def test_saved_arch_guard_and_label_mapping(self):
        cfg = yaml.safe_load(entry.ARCH.read_text())
        labels = yaml.safe_load(entry.LABELS.read_text())
        orig = historical("config/arch/sjnet_pointnet_gated_local3_stablelr.yaml")
        with tempfile.TemporaryDirectory() as temp:
            ref = Path(temp)
            with self.assertRaises(FileNotFoundError):
                entry.verify_run_recipe(cfg, labels, ref)
            (ref/"arch_cfg.yaml").write_text(orig)
            (ref/"data_cfg.yaml").write_text(historical("config/labels/semantic-kitti.yaml"))
            entry.verify_run_recipe(cfg, labels, ref)
            cfg["train"]["lr"] *= 2
            with self.assertRaises(ValueError):
                entry.verify_run_recipe(cfg, labels, ref)

    def test_real_train_loop_lr_against_historical_scheduler(self):
        # Exercise the formal epoch loop with batch I/O and checkpoint writes replaced.
        cfg = yaml.safe_load(entry.ARCH.read_text())
        t = recipe.Trainer.__new__(recipe.Trainer)
        t.ARCH, t.start_epoch, t.best_train_iou, t.best_val_iou = cfg, 0, 0, -float("inf")
        t.logger, t.writer, t.parser, t.model = Mock(), Mock(), Mock(), Mock()
        t.device, t.loss_w = torch.device("cpu"), torch.ones(20)
        t.parser.get_n_classes.return_value = 20
        t.early_stopping = recipe.EarlyStopping(**cfg["train"]["early_stopping"])
        t.optimizer = torch.optim.AdamW([nn.Parameter(torch.zeros(()))],lr=.002, weight_decay=.005)
        t.scheduler = recipe.build_scheduler(t.optimizer, cfg["train"])
        rates = []
        def train_epoch(**kwargs):
            rates.append(kwargs["optimizer"].param_groups[0]["lr"])
            kwargs["optimizer"].step()
            return (0.,0.,0.,0.)
        t.train_epoch = train_epoch
        t.validate = lambda **kwargs: (0., t.current_epoch / 100, 0.)
        t._save_checkpoint = Mock()
        t.train()
        source = historical("lib/trainer/trainer_PointNet_Gated_StableLR.py")
        scope = dict(torch=torch, optim=torch.optim, nn=nn, SequentialLR=SequentialLR,
                     CosineAnnealingLR=CosineAnnealingLR,LambdaLR=LambdaLR)
        definitions(source, {"scheduler_preview", "build_scheduler"}, scope)
        orig_cfg = yaml.safe_load(historical("config/arch/sjnet_pointnet_gated_local3_stablelr.yaml"))
        self.assertEqual(rates, scope["scheduler_preview"](orig_cfg["train"], through_epoch=69))
        self.assertEqual(len(rates),70)
        print("LR", [(i,rates[i]) for i in (0,1,4,5,10,18,30,50,69)])

    def test_loss_and_ema_implementations_match_c2(self):
        def functions(source):
            return {n.name:ast.dump(n) for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef)}
        old = functions(historical("lib/trainer/trainer_PointNet_Gated_StableLR.py"))
        new = functions(inspect.getsource(recipe))
        for name in ("build_scheduler","_mix_losses","_compute_boundary_gt","_update_ema","_build_ema_model"):
            self.assertEqual(old[name],new[name],name)

    def test_reject_foreign_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"best_val.path"
            torch.save(dict(experiment="Step C.2"),path)
            with self.assertRaises(ValueError):
                load_best(path,{},{})


if __name__=="__main__":
    unittest.main()
