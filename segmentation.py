# -*- coding: utf-8 -*-
"""
Created on Fri Apr 11 15:22:01 2025

TODO: make nice, currently just copy of the relevant jupyter cells without comments
TODO: work with the feature list
TODO: make a metadata/config file from the training with feature lists, training path,  feature importance, used slices etc.
TODO: only read this config file to initiate the segmentation

@author: ROFISCHE
"""

# modules
import os
import xarray as xr
import numpy as np
import dask
import dask.array
import pickle

from dask.distributed import Client #, LocalCluster
import socket
import subprocess
import h5py
# import logging
import warnings
warnings.filterwarnings('ignore')
import json
import argparse

from datetime import datetime

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1', 'True'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0', 'False'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
        
def load_im_dask(datapath, name, ts=None):
    splitname = name.split('_')
    ts = int(splitname[-3][:-3])
    entry = '/entry'+f'{ts:04d}'+'/reconstruction/results/data'
    tsentry =  '/entry'+f'{ts:04d}'+'/reconstruction/configuration/acquisition/end_time'
    # print(name, entry, tsentry)
    path = os.path.join(datapath, name)
    file = h5py.File(path)
    da = dask.array.from_array(file[entry])
    byte_data = file[tsentry][()]
    timestamp = datetime.fromisoformat(byte_data.decode()).timestamp() # ChatGPT
    return da, timestamp

def stack_4D(datapath):
    names = os.listdir(datapath)
    names.sort()
    data = []
    timestamps = []
    for name in names:
        da, timestamp = load_im_dask(datapath, name)
        data.append(da)
        timestamps.append(timestamp)
    timestamps = np.array(timestamps)
    Stack = dask.array.stack(data, axis=3)
    return Stack, names, timestamps


ESRFhome = '/home/esrf/rofische'

parser = argparse.ArgumentParser(description='mostly path parameters')
parser.add_argument('-tp', '--training_path', type=str, default ='', help = 'training path as used in the jupyter notebook')
# parser.add_argument('-s', '--sample', type=str, default ='', help = 'sample name as used in juypter for taining_path_sample')
parser.add_argument('-clf', '--classifier', type=str, default='', help = 'path to the classifier file saved by sklearn')
parser.add_argument('-lts', '--last_time_step', type=int, default=90, help = 'last time step to consider (crops the 4D volume)')
parser.add_argument('-tc', '--use_time_coord', type = str2bool, default=True, help = 'wheter the classifierused the time coordinate')

args = parser.parse_args()
training_path = args.training_path
# sample = args.sample
clf_path = args.classifier
use_time_coord = args.use_time_coord
lts = args.last_time_step # move to config gile

from dask import config as cfg

cfg.set({'distributed.scheduler.worker-ttl': None, # Workaround so that dask does not kill workers while they are busy fetching data: https://dask.discourse.group/t/dask-workers-killed-because-of-heartbeat-fail/856, maybe this helps: https://www.youtube.com/watch?v=vF2VItVU5zg?
        'distributed.admin.low-level-log-length': 100 #potential workaround for ballooning scheduler memory https://baumgartner.io/posts/how-to-reduce-memory-usage-of-dask-scheduler/
        }) # still relevant ?

#paths
host = socket.gethostname()
print(host)

if host[:3] == 'hpc': #
    temppath = '/tmp_14_days/robert'
    memlim = '780GB'
    home = ESRFhome 
    pytrainpath = os.path.join(home,'lib/pytrainseg')
else:
    print('host '+host+' currently not supported')

scheduler_dict = json.load(open(os.path.join(home, 'scheduler.json'),'r'))
scheduler_address = scheduler_dict['address']
# get the ML functions, TODO: make a library once it works/is in a stable state


cwd = os.getcwd()
os.chdir(pytrainpath)
from feature_stack import image_filter
from training import training

pytrain_git_sha = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).decode().strip()
os.chdir(cwd)

######## parse some arguments
######## need to be consitent with original jupyter notebook#for classifier filepath
dim1 = 36 #better use multiple of chunk size !?  <-- tune this parameter to minimize imax, jmax and the size of the result
#################
#############


#dask.config.config['temporary-directory'] = training_path
def boot_client(dashboard_address=':35000', memory_limit = memlim, n_workers=2, scheduler_address = scheduler_address): # 2 workers appears to be the optimum, will still distribute over the full machine
    # tempfolder = temppath  #a big SSD is a major adavantage to allow spill to disk and still be efficient. large dataset might crash with too small SSD or be slow with normal HDD
    #cluster = LocalCluster(dashboard_address=dashboard_address, memory_limit = memory_limit, n_workers=n_workers, silence_logs=logging.ERROR) #settings optimised for mpc2959, play around if needed, if you know nothing else is using RAM then you can almost go to the limit
    #client = Client(cluster) #don't show warnings, too many seem to block execution
    client = Client(scheduler_address)
    print('Dashboard at '+client.dashboard_link)
    return client #, cluster

def reboot_client(client, dashboard_address=':35000', memory_limit = memlim, n_workers=2, scheduler_address = scheduler_address):
    client.shutdown()
    #cluster = LocalCluster(dashboard_address=dashboard_address, memory_limit = memory_limit, n_workers=n_workers, silence_logs=logging.ERROR)
    #client = Client(cluster)
    client = Client(scheduler_address)
    return client

#client, cluster = boot_client()
client = boot_client()

# imagepath = os.path.join(training_path, '00_'+sample+'_cropped_4D_filtered_fixed.nc')
# file = h5py.File(imagepath)

# chunk_space = dim1 # potential for optmisation by matching chunksize with planned image filter kernels and file structure on disk for fast data streaming
# chunks = (chunk_space,chunk_space,chunk_space,len(file['timestep']))
# da = dask.array.from_array(file['image_data'], chunks= chunks)

sample = '024_large_02_3uls'
scan = '0004'
toppath = '/data/visitor/ihmi1620/id19/20261006'

# input paths
procpath = os.path.join(toppath, 'PROCESSED_DATA')
samplepath = os.path.join(procpath, sample, sample+'_'+scan)
int16_volumepath = os.path.join(samplepath, 'reconstructed_volumes','cast_volume')
Stack, names, timestamps = stack_4D(int16_volumepath)
da = Stack[...,:lts].astype(dask.array.float32)


IF = image_filter(sigmas = [0,1,3,6])   #TODO: read from meta
IF.data = da
shp = da.shape
shp_raw = shp

IF.prepare()
IF.stack_features()
#IF.reduce_feature_stack(feature_names_to_use)
IF.make_xarray()

training_path_sample = os.path.join(training_path, sample)
if not os.path.exists(training_path_sample):
    os.mkdir(training_path_sample)

TS = training(training_path=training_path_sample)
TS.client = client
IF.client = client
#TS.cluster = cluster
#IF.cluster = cluster
TS.memlim = memlim
TS.n_workers = 2

TS.feat_data = IF.feature_xarray
IF.combined_feature_names = list(IF.feature_names) + list(IF.feature_names_time_independent)
TS.combined_feature_names = IF.combined_feature_names

clf = pickle.load(open(clf_path,'rb'))
clf.n_jobs = 64
feat = TS.feat_data['feature_stack']
feat_idp = TS.feat_data['feature_stack_time_independent']

def round_up(val, dec=1):
    rval = np.round(val, dec)
    if rval < val:
        rval = rval+10**(-dec)
    rval = np.round(rval, dec) # to get rid of floating point uncertainties
    return rval

def calculate_part(part):
    if type(part) is not np.ndarray:
        fut = client.scatter(part)
        fut = fut.result()
        fut = fut.compute()
        part = fut
    return part

def get_the_client_back(client):
    try:
        client.restart()
    except:
        client = reboot_client(client)
    if not len(client.cluster.workers)>1:   
        client = reboot_client(client)
    return client

# shp = feat.shape[:-1]
shp = shp_raw

# aspect ratio 
dimsize = np.sort(shp[:-1] )
aspect = round_up(dimsize[-1]/dimsize[-2])

# check length of loops to process entire dataset, estimate size of obtained sub-feature to avoid out-of-memory issues

dim2 = int(round_up(aspect*dim1, 0))

dim = [dim1, dim1, dim1]
dim[np.argmax(shp[:3])] = dim2

imax = int(round_up(shp[0]/dim[0], 0))
jmax = int(round_up(shp[2]/dim[2], 0))

print(imax, jmax)

piecepath = os.path.join(os.path.join(training_path_sample, 'segmentation_pieces'))

restart_i = 0
restart_j = 0  #replace with the iterations you coudl reach before dask crashed
# get from the written files the restart coordinates
print(piecepath)
if os.path.exists(piecepath):
    ij_mat = np.zeros((imax,jmax), dtype=bool)
    for filename in os.listdir(piecepath):
        i = int(filename.split('_')[2])
        j = int(filename.split('_')[4])
        ij_mat[i,j] = True
        restart_i = int(np.min(np.argmin(ij_mat, axis=0)))
        restart_j = int(np.max(np.argmin(ij_mat, axis=1)))

print('restarting at:',restart_i, restart_j)
# restart_i = 0
# restart_j = 14

# elapsed walltime: subprocess.check_output(['squeue','-u', 'fische_r']).decode().strip().split(' ')[-8]

# piecepath = os.path.join(os.path.join(temppath, 'segmentation_pieces'))
if not os.path.exists(piecepath):
    os.mkdir(piecepath)

for i in range(restart_i,imax):
    print(str(i+1)+'/'+str(imax))
    start_j = 0
    if i == restart_i:
        start_j = restart_j
    for j in range(start_j,jmax):
        print(j+1)
        tmpfile = os.path.join(piecepath, 'seg_i_'+str(i)+'_j_'+str(j)+'_.p')
        if os.path.exists(tmpfile):
            print(i,j,'already exists, skipping')
            continue
        
        part = feat[i*dim[0]:(i+1)*dim[0],:,j*dim[2]:(j+1)*dim[2],:,:] 
        part_idp = feat_idp[i*dim[0]:(i+1)*dim[0],:,j*dim[2]:(j+1)*dim[2],:]  
        
        part = calculate_part(part)
        #client = get_the_client_back(client)
        part_idp = calculate_part(part_idp)
        #client = get_the_client_back(client)
        
        part_idp = np.stack([part_idp]*shp[-1], axis=-2)[:,:,:,0,:,:] #expand in time, a bit ugly, could maybe be more elegant
        part = np.concatenate([part, part_idp], axis = -1)
        del part_idp # drop the time independent part, is this garbage collected?

        shp_orig = part.shape
        ### add the time coordinate
        if use_time_coord:
            loc_t = np.ones(shp_orig[:-1], dtype = part.dtype) * np.arange(shp_orig[3], dtype=part.dtype)
            part = np.concatenate([part, loc_t[...,None]], axis=-1)
        num_feat = part.shape[-1]  
        part = part.reshape(-1,num_feat)
        
        seg = clf.predict(part).astype(np.uint8)

        # put segs together when all calculated
        seg = seg.reshape(shp_orig[:4])

        pickle.dump(seg, open(tmpfile, 'wb'))
        
segs = np.zeros(shp_raw, dtype=np.uint8)

for filename in os.listdir(piecepath):
    seg = pickle.load(open(os.path.join(piecepath, filename),'rb'))
    i = int(filename.split('_')[2])
    j = int(filename.split('_')[4])
    ### not sure if this switch cases are necessary
    print(filename)
    seg_shp = seg.shape
    #read the seg shape and anchor it at the correspnding position
    a = i*dim[0]
    b = a + seg_shp[0] 
    c = j*dim[2]
    d = c + seg_shp[2]
    e = seg_shp[1]
    segs[a:b,:e,c:d,:] = seg

    
# TODO: add metadat and time data from original dataset   
shp = segs.shape
segdata = xr.Dataset({'segmented': (['x','y','z','timestep'], segs),},
                               coords = {'x': np.arange(shp[0]),
                               'y': np.arange(shp[1]),
                               'z': np.arange(shp[2]),
                               'timestep': np.arange(shp[3]),
                               'feature': TS.combined_feature_names}
                     )
segdata.attrs['pytrain_git'] = pytrain_git_sha

segpath = os.path.join(training_path_sample, sample+'_segmentation.nc')
segdata.to_netcdf(segpath)
