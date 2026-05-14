import argparse
import os
import torch
import numpy as np
from exp.exp_ccm_zero_vae_2 import Exp_CCM
from utils.tools import string_split
import math
from torchinfo import summary
parser = argparse.ArgumentParser(description='CCM')
# 添加profiler相关导入
import cProfile
import pstats
import io
import psutil

# model: PatchTST / DLinear / TSMixer / TimesNet

seed=25
np.random.seed(seed)
torch.manual_seed(seed)
torch.backends.cudnn.deterministic=True
# torch.use_deterministic_algorithms(True)

parser.add_argument('--data', type=str, default='ECL', help='data')
parser.add_argument('--test_data', type=str, default='ETTm2', help='data')
parser.add_argument('--zero_shot_test', type=bool, default=False)
parser.add_argument('--model', type=str, default='PatchTST', help='model')
parser.add_argument('--root_path', type=str, default='./datasets/ETT-small/', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')  
parser.add_argument('--data_split', type=str, default='0.7,0.1,0.2',help='train/val/test split, can be ratio or number')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location to store model checkpoints')
parser.add_argument('--data_dim', type=int, default=7, help='Number of dimensions of the MTS data (D)')

parser.add_argument('--latent_dim', type=int, default=16, help='latent_dim')


parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')

parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
parser.add_argument('--learning_rate', type=float, default=1e-3, help='optimizer initial learning rate')
parser.add_argument('--train_epochs', type=int, default=20, help='train epochs')
parser.add_argument('--individual', type=str, default="c", help="i: individual; c: cluster, else: all-in dimension")
parser.add_argument('--beta', type=float, default=0.3, help="loss weight for similarity loss")
parser.add_argument('--in_len', type=int, default=96, help='input MTS length (T)')
parser.add_argument('--label_len', type=int, default=48, help='label MTS length (T)')
parser.add_argument('--out_len', type=int, default=48, help='output MTS length (\tau)')


parser.add_argument('--dropout', type=float, default=0.3, help='dropout')
parser.add_argument('--n_layers', type=int, default=4, help='num of encoder layers (N)')
parser.add_argument('--d_ff', type=int, default=64, help='dimension of MLP in transformer')
parser.add_argument('--cluster_ratio', type=float, default=0.3, help="ratio of clusters")


## model parameters
parser.add_argument('--d_model', type=int, default=512, help='dimension of hidden states (d_model)')
parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
parser.add_argument('--attn_dropout', type=float, default=0.3, help='attention dropout')
parser.add_argument('--pre_norm', type=bool, default=False, help='pre normalization')
parser.add_argument('--stride', type=int, default=8, help="stride")
parser.add_argument('--pretrain_head', type=bool, default=False, help='pretrain head')
parser.add_argument('--patch_len', type=int, default=16, help='patch length (L_seg)')
parser.add_argument('--max_seq_len', type=int, default=1024, help="maximum number of sequence_length")
parser.add_argument('--padding_patch', type=str, default='end', help='None: None; end: padding on the end')



parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
parser.add_argument('--lradj', type=str, default='type1',help='adjust learning rate')
parser.add_argument('--itr', type=int, default=1, help='experiments times')
parser.add_argument('--save_pred', action='store_true', help='whether to save the predicted future MTS', default=True)
parser.add_argument('--cuda', type=int, default=0, help='GPU device.')

parser.add_argument('--inverse', type=bool, default=True, help='inverses')
parser.add_argument('--is_decomp', type=int, help='decompsition')

#xlstm
parser.add_argument('--num_heads', type=int, default=0, help='num_heads.')
parser.add_argument('--conv1d_kernel_size', type=int, default=0, help='conv1d_kernel_size.')
parser.add_argument('--num_blocks', type=int, default=0, help='num_blocks.')

#kan
parser.add_argument('--down_sampling_window', type=int, default=2, help='down_sampling_window')
parser.add_argument('--e_layers', type=int, default=3, help='conv1d_kernel_size.')
parser.add_argument('--embed', type=str, default='timeF', help='embed.')
parser.add_argument('--freq', type=str, default='h', help='freq.')
parser.add_argument('--use_norm', type=int, default=1, help='use_norm')
parser.add_argument('--down_sampling_layers', type=int, default=3, help='down_sampling_layers.')
parser.add_argument('--begin_order', type=int, default=1, help='begin_order.')

#ppdformer
parser.add_argument('--patchH', type=int, default=3, help='patchH.')
parser.add_argument('--patchW', type=int, default=2, help='patchW.')
parser.add_argument('--strideH', type=int, default=2, help='strideH.')
parser.add_argument('--strideW', type=int, default=1, help='strideW')
parser.add_argument('--factor', type=int, default=5, help='factor')
parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--normal', type=int,  default=1, help='use normal for patches')
parser.add_argument('--attention', type=int, default=0, help='use attention for patches')

parser.add_argument('--percent', type=int, default=10)
parser.add_argument('--decay_fac', type=float, default=0.75)
parser.add_argument('--gpt_layers', type=int, default=3)
parser.add_argument('--is_gpt', type=int, default=1)

#informer
parser.add_argument('--d_layers', type=int, default=3, help='d_layer.')

parser.add_argument('--num_kernels', type=int, default=3, help='num_kernels.')
parser.add_argument('--top_k', type=int, default=5, help='top_k.')

#filterts
parser.add_argument('--quantile', type=float, default=0.90, help='quantile for freq')
parser.add_argument('--bandwidth', type=float, default=1, help='static filter bandwidth')
parser.add_argument('--filter_type', type=str, default='all', help='filter type')
parser.add_argument('--top_K_static_freqs', type=int, default=10, help='build static filter')

#timermixer
parser.add_argument('--channel_independence', type=int, default=1,
                    help='0: channel dependence 1: channel independence for FreTS model')
parser.add_argument('--decomp_method', type=str, default='moving_avg',
                    help='method of series decompsition, only support moving_avg or dft_decomp')
parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
parser.add_argument('--down_sampling_method', type=str, default=None,
                    help='down sampling method, only support avg, max, conv')

#timermixerpp
parser.add_argument('--channel_mixing', type=int, default=1,
                help='0: channel mixing 1: whether to use channel_mixing')
parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')

#MSGNET   

parser.add_argument('--conv_channel', type=int, default=32, help='conv_channel')
parser.add_argument('--skip_channel', type=int, default=32, help='skip_channel')
parser.add_argument('--node_dim', type=int, default=10, help='each node embbed to dim dimentions')
parser.add_argument('--gcn_depth', type=int, default=2, help='')
parser.add_argument('--gcn_dropout', type=float, default=0.3, help='')
parser.add_argument('--propalpha', type=float, default=0.3, help='')

args = parser.parse_args()


if args.zero_shot_test is False:
    args.test_data = args.data

data_parser = {
    'ETTh1':{'data':'ETTh1.csv', 'data_dim':7, 'split':[12*30*24, 4*30*24, 4*30*24]},
    'ETTm1':{'data':'ETTm1.csv', 'data_dim':7, 'split':[4*12*30*24, 4*4*30*24, 4*4*30*24]},
    'ETTh2':{'data':'ETTh2.csv', 'data_dim':7, 'split':[12*30*24, 4*30*24, 4*30*24]},
    'ETTm2':{'data':'ETTm2.csv', 'data_dim':7, 'split':[4*12*30*24, 4*4*30*24, 4*4*30*24]},
    'WTH':{'data':'WTH.csv', 'data_dim':12, 'split':[0.7, 0.1, 0.2]},
    'ECL':{'data':'ECL.csv', 'data_dim':321, 'split':[0.7, 0.1, 0.2]},
    'ILI':{'data':'ILI.csv', 'data_dim':7, 'split':[0.7, 0.1, 0.2]},
    'TRF':{'data':'TRF.csv', 'data_dim':862, 'split':[0.7, 0.1, 0.2]},
    'EXR':{'data':'EXR.csv', 'data_dim':8, 'split':[0.7, 0.1, 0.2]},
    'Rain_J340':{'data':'J340_final.csv', 'data_dim':6, 'split':[0.7, 0.1, 0.2]},
    'Rain':{'data':'JFNG_data_15min.csv', 'data_dim':6, 'split':[0.7, 0.1, 0.2]},
    'Rain_ZIMM':{'data':'ZIMM_final.csv', 'data_dim':6, 'split':[0.7, 0.1, 0.2]},
    'Rain_P095':{'data':'P095_final.csv', 'data_dim':6, 'split':[0.7, 0.1, 0.2]},
    'Rain_BFTA':{'data':'BFTA_final.csv', 'data_dim':6, 'split':[0.7, 0.1, 0.2]},
    'Rain_MTLA':{'data':'MTLA_final.csv', 'data_dim':6, 'split':[0.7, 0.1, 0.2]},
    'Rain_ARTA':{'data':'ARTA_final.csv', 'data_dim':6, 'split':[0.7, 0.1, 0.2]},
}
if args.data in data_parser.keys():
    data_info = data_parser[args.data]
    args.data_path = data_info['data']
    args.data_dim = data_info['data_dim']
    args.data_split = data_info['split']
else:
    args.data_split = string_split(args.data_split)
    
args.freq = "t" if args.data in ["ETTm1", "ETTm2"] else "h"
args.test_data_path = data_parser[args.test_data]['data']
args.test_data_split = data_parser[args.data]['split']



# args.n_cluster = math.ceil(args.data_dim * args.cluster_ratio)
args.n_cluster = 6
print('Args in experiment:')
print(args)


Exp = Exp_CCM

for ii in range(args.itr):
    # setting record of experiments
    setting = '{}_{}_{}_il{}_ol{}_pl{}_ratio{}_dm{}_nh{}_el{}_itr{}_is_decomp{}_ncluster{}'.format(args.model, args.individual, args.data, 
                args.in_len, args.out_len, args.patch_len, args.cluster_ratio,
                args.d_model, args.n_heads, args.n_layers, ii, args.is_decomp, args.n_cluster)

    exp = Exp(args) # set experiments
    print('>>>>>>>start training on: {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
    # exp.train(setting)

    
    print('>>>>>>>testing on {}: {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(args.test_data, setting))
    exp.test(setting, args.save_pred)
    
    
