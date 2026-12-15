# Path to the downloaded CLIP official weights.
# See: https://github.com/openai/CLIP/blob/a9b1bf5920416aaeaec965c25dd9e8f98c864f16/clip/clip.py#L30
CLIP_VIT_B16_PATH = ''
CLIP_VIT_B32_PATH = ''
CLIP_VIT_L14_PATH = ''

DWCONV3D_DISABLE_CUDNN = True

DATASETS = {
    'ssv2': dict(
        TRAIN_ROOT='/ssv2/20bn-something-something-v2',
        VAL_ROOT='/ssv2/20bn-something-something-v2',
        TRAIN_LIST='/zly/m2clip/ssv2_train.txt',
        VAL_LIST='/m2clip/ssv2_val.txt',
        NUM_CLASSES=174,
    ),
    'k400': dict(
        TRAIN_ROOT='/k400_train',
        VAL_ROOT='/k400_test',
        TRAIN_LIST='/k400_train2.txt',
        VAL_LIST='/k400_val2.txt',
        NUM_CLASSES=400,
    ),
    'hmdb51': dict(
        TRAIN_ROOT='/hmdb51/',
        VAL_ROOT='/hmdb51/',
        TRAIN_LIST='/ucf101_val.txt',
        VAL_LIST='/hmdb51_val.txt',
        NUM_CLASSES=51,
    ),
    'ucf101': dict(
        TRAIN_ROOT='/UCF101_videos/UCF101/',  
        VAL_ROOT='/UCF101_videos/UCF101/',    
        TRAIN_LIST='/ucf101_val.txt', # 占位
        VAL_LIST='/ucf101_val1.txt', 
        NUM_CLASSES=101,
    ),
}
