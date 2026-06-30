"""Multi-prototype (k-NN) joint repair for ALL flagged classes — joint-validation of the
bake-off's #2 winner (multiproto). Routes every flagged class through joint_repair's k-NN
path (k=3 over the shots = multi-prototype) instead of a single mean. Reports
global/stable macro-F1 over 180 classes (sees collateral). Compare after_knn_joint to the
NCM joint baseline 0.6008."""
import os, sys
ROOT="/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(ROOT,"scripts/analysis"))
os.environ.setdefault("JR_OUT_RES", os.path.join(ROOT,"results/repair/joint_repair_knnall_v01"))
import joint_repair_allflagged as jr
jr.KNN_CLASSES = set(range(180))   # every flagged class -> multi-prototype k-NN path
if __name__=="__main__":
    print("Multi-prototype (k-NN) joint repair, all flagged classes ->", jr.OUT_RES)
    jr.main()
