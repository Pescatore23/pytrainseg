# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 14:17:39 2026

@author: ROFISCHE
"""

import numpy as np
import os


def round_up(val, dec=1):
    rval = np.round(val, dec)
    if rval < val:
        rval = rval+10**(-dec)
    rval = np.round(rval, dec) # to get rid of floating point uncertainties
    return rval


piecepath = 'dummy'

test = np.zeros((200,300,500,5), dtype=bool)
dim1 = 36

shp = test.shape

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

restart_i = 0
restart_j = 0 

temp_dict = {}

feat = test

for i in range(restart_i,imax):
    print(str(i+1)+'/'+str(imax))
    start_j = 0
    if i == restart_i:
        start_j = restart_j
    for j in range(start_j,jmax):
        print(j+1)
        tmpfile = os.path.join(piecepath, 'seg_i_'+str(i)+'_j_'+str(j)+'_.p')
        
        part = feat[i*dim[0]:(i+1)*dim[0],:,j*dim[2]:(j+1)*dim[2],:]
        part = np.ones(part.shape, dtype=test.dtype)
        
        temp_dict[tmpfile] = part.copy()
        
        
#put everything back together

segs = np.zeros(shp, dtype=bool)

for filename in temp_dict:
    i = int(filename.split('_')[2])
    j = int(filename.split('_')[4])
    ### not sure if this switch cases are necessary
    print(filename)
    seg = temp_dict[filename]
    seg_shp = seg.shape
    #read the seg shape and anchor it at the correspnding position
    a = i*dim[0]
    b = a + seg_shp[0]
    
    c = j*dim[2]
    d = c + seg_shp[2]
    
    e = seg_shp[1]
    
    segs[a:b,:e,c:d,:] = seg
        
        
print(np.count_nonzero(~segs))