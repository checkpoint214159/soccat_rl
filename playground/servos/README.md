# HD-1910 motor models

Friction and motor parameters (BAM M6) of the Feetech HD-1910-C001, unchanged copies of two public fits, both Apache-2.0:

- `hd1910-feetech.json`: Feetech, https://gitee.com/ftservo/ftservo-bam `bam/params/feetech_hd1910_7_4V/m6.json`
  (sha256 81a441fb...). Duty per rad and unit of P: 0.163.
- `hd1910-luwu.json`: LuwuDynamics, https://github.com/LuwuDynamics/xgoduck_rl at 326d77a,
  `src/mjlab_microduck/robot/xgoduck/params/1910_m6.json` (sha256 ef2d51ad...). Duty per rad and unit of P: 0.166 x 1.3217.

They disagree (stall torque at 7.4 V: 1.37 and 0.91 N.m) and neither has been checked against one of our servos.
Neither contains the servo's own D term: set D = 0 on the real servo to match.
