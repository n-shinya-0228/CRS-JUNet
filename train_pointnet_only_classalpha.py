#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.

import argparse   #comandline
import subprocess   #not use
import datetime   #get datetime
import copy
import yaml   #read yamlfile
from shutil import copyfile   #copy file and directory
import sys
import os
import os.path as osp
from loguru import logger   #log library

TRAINER_DIR = osp.join(osp.dirname(osp.abspath(__file__)), "lib", "trainer")
if TRAINER_DIR not in sys.path:
  sys.path.insert(0, TRAINER_DIR)
from trainer_PointNetOnly_ClassAlpha import Trainer


# loguru: https://github.com/Delgan/loguru
def set_logger(log_path):   
    logger.add(log_path)
    #logger.add(sys.stdout, colorize=True, format="{message}")
    logger.add(sys.stderr, format="{time} {level} {message}", level="WARNING")

    return logger

if __name__ == '__main__':
  parser = argparse.ArgumentParser("./train_pointnet_only_classalpha.py", allow_abbrev=False)
  parser.add_argument(
      '--dataset', '-d',
      type=str,
      required=True,
      help='Dataset to train with. No Default',
  )
  parser.add_argument(
      '--arch_cfg', '-ac',
      type=str,
      required=True,
      help='Architecture yaml cfg file. See /config/arch for sample. No default!',
  )
  parser.add_argument(
      '--data_cfg', '-dc',
      type=str,
      required=False,
      default='config/labels/semantic-kitti.yaml',
      help='Classification yaml cfg file. See /config/labels for sample. No default!',
  )
  parser.add_argument(
      '--log', '-l',
      type=str,
      required=True,
      help='Directory to put the log data.'
  )
  parser.add_argument(
      '--pretrained', '-p',
      type=str,
      required=False,
      default=None,
      help='Directory to get the pretrained model. If not passed, do from scratch!'
  )
  parser.add_argument(
      '--resume', '-r',
      type=str,
      required=False,
      default=None,
      help='Path to the checkpoint to resume training from (e.g., logs/im_100_train/latest.path)'
  )
  parser.add_argument(
      '--smoke_batches', type=int, default=0,
      help='Use 3 for three training batches and one validation batch; 0 for full training.'
  )
  parser.add_argument(
      '--smoke_train_only', action='store_true',
      help='Smoke only: use training frames for eval-path checks when validation caches are unavailable.'
  )
  parser.add_argument('--alpha_mode', choices=('global', 'hard', 'soft'), default=None,
                      help='Override model.alpha_mode and save the effective config.')
  FLAGS, unparsed = parser.parse_known_args()       #引数を解析

  if unparsed:
    parser.error(f"Unrecognized arguments: {' '.join(unparsed)}")
  if FLAGS.pretrained is not None or FLAGS.resume is not None:
    parser.error("H4 starts from scratch; pretrained/resume are not accepted")
  if FLAGS.smoke_train_only:
    parser.error("H4 smoke requires the configured validation split")
  if FLAGS.smoke_batches not in (0, 3):
    parser.error("--smoke_batches must be 0 (full training) or 3 (bounded smoke)")
  if FLAGS.smoke_batches and (FLAGS.resume or FLAGS.pretrained):
    parser.error("Smoke tests must start from scratch")
  if FLAGS.smoke_train_only and not FLAGS.smoke_batches:
    parser.error("--smoke_train_only requires --smoke_batches; it cannot be used for full training")
  if osp.exists(FLAGS.log) and FLAGS.resume is None:
    parser.error(f"Log path already exists: {FLAGS.log}. Choose a new directory; nothing was deleted.")

  # create log folder
  try:
    if os.path.isdir(FLAGS.log):
      logger.info(f"Resuming training... Keeping existing log folder: {FLAGS.log}")
    else:
      os.makedirs(FLAGS.log)
  except Exception as e:
    print(e)
    print("Error creating log directory. Check permissions!")
    raise SystemExit(1)

  logger = set_logger(osp.join(FLAGS.log, 'log.txt'))     #log.txt にログを保存する設定

  # print summary of what we will do
  logger.info("----------")
  logger.info("INTERFACE:")
  logger.info("dataset", FLAGS.dataset)
  logger.info("arch_cfg", FLAGS.arch_cfg)
  logger.info("data_cfg", FLAGS.data_cfg)
  logger.info("log", FLAGS.log)
  logger.info("pretrained", FLAGS.pretrained)
  logger.info("----------\n")

  # open arch config file
  try:
    logger.info("Opening arch config file %s" % FLAGS.arch_cfg)     #開いた YAML の内容を読み込み、Python の辞書やリストなどの構造に変換する。
    with open(FLAGS.arch_cfg, 'r') as stream:
      ARCH = yaml.safe_load(stream)
  except Exception as e:
    logger.warning(e)
    logger.warning("Error opening arch yaml file.")
    raise SystemExit(1)

  if FLAGS.alpha_mode is not None:
    ARCH['model']['alpha_mode'] = FLAGS.alpha_mode

  # open data config file
  try:
    logger.info("Opening data config file %s" % FLAGS.data_cfg)
    with open(FLAGS.data_cfg, 'r') as stream:
      DATA = yaml.safe_load(stream)
  except Exception as e:
    logger.warning(e)
    logger.warning("Error opening data yaml file.")
    raise SystemExit(1)

  # does model folder exist?
  if FLAGS.pretrained is not None:      #指定された事前学習モデルのフォルダが存在するかチェック。
    if os.path.isdir(FLAGS.pretrained) or os.path.isfile(FLAGS.pretrained):
      logger.info("pretrained path exists! Using model from %s" % (FLAGS.pretrained))
    else:
      logger.warning("model folder doesnt exist! Start with random weights...")
  else:
    logger.warning("No pretrained directory found.")

  # copy all files to log folder (to remember what we did, and make inference
  # easier). Also, standardize name to be able to open it later
  try:
    logger.info("Copying files to %s for further reference." % FLAGS.log)     #実行時の設定を保存するため、yamlファイルをログディレクトリにコピー。
    with open(FLAGS.log + "/arch_cfg.yaml", "w") as stream:
      yaml.safe_dump(ARCH, stream, sort_keys=False)
    copyfile(FLAGS.data_cfg, FLAGS.log + "/data_cfg.yaml")
  except Exception as e:
    logger.warning(e)
    logger.warning("Error copying files, check permissions. Exiting...")
    raise SystemExit(1)

  # create trainer and start the training
  trainer_data = DATA
  if FLAGS.smoke_train_only:
    trainer_data = copy.deepcopy(DATA)
    trainer_data['split']['valid'] = []
    trainer_data['split']['test'] = []
    logger.warning("TRAIN-ONLY SMOKE: evaluation uses training frames for code/memory checks, not validation scores. Original split/config files are unchanged.")
  trainer = Trainer(ARCH, trainer_data, FLAGS.dataset, FLAGS.log, logger, FLAGS.pretrained, ARCH['model']['use_mps'], FLAGS.resume)
  try:
    if FLAGS.smoke_batches:
      from smoke_PointNetOnly_ClassAlpha import run_smoke_test
      run_smoke_test(trainer, FLAGS.smoke_batches, train_only=FLAGS.smoke_train_only)
    else:
      trainer.train()
  finally:
    trainer.writer.close()
