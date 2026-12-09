#!/usr/bin/python3
from enum import Enum
import os

import numpy as np
#import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf
import random

#import skimage

# This is a sample Python script.
class morseData():
    class lastMarkType(Enum):
        spaceChar = 0
        spaceWord = 1
        spaceIdle = 2

    def __init__(self):
        self.createIDX()

    def WPM2TditMs(self, wpm):
        return 1200 / wpm

    def TditMs2WPM(self, ms):
        return 1200 / ms

    def generateTiming(self,char, wpm, lastMarkTime):
        timingSeq = []
        tdit = self.WPM2TditMs(wpm)
        seq = self.getMorseSeqFwd(char)
        for element in seq:
            if element == 0:
                timingSeq.append(tdit) # dit
            else:
                timingSeq.append(3*tdit) # dah
            timingSeq.append(tdit) # mark

        lastMark = None
        if lastMarkTime == self.lastMarkType.spaceChar:
            lastMark = tdit * 3
        elif lastMarkTime == self.lastMarkType.spaceWord:
            lastMark = tdit * 7
        else:
            lastMark = -1
        timingSeq.pop()
        timingSeq.append(lastMark)
        while len(timingSeq) < 11:
            timingSeq.append(-1)
        return timingSeq




    def getNodeIdx(self, idx):
        return self.idxList[idx]

    def getNodeChar(self, char):
        return self.SYMBOLTREE[char]

    def createIDX(self):
        self.idxList = []
        for key in self.SYMBOLTREE:
            entry = self.SYMBOLTREE[key]
            entry.append(key)
            self.idxList.append(entry)

    def getMorseSeqFwd(self, char):
        seqRev = self.getMorseSeqRev(char)
        return list(reversed(seqRev))

    def getMorseSeqRev(self, char):
        seq = []
        step = self.getNodeChar(char.upper())

        while True:
            seq.append(step[2])
            step  = self.getNodeIdx(step[1])
            if step[1] == 99:
                break
        return seq

    def decodeMorseSeq(self, seq):
        step = self.getNodeIdx(0)
        for element in seq:
            if element == 0:
                next = step[0][0]
            else:
                next = step[0][1]
            step = self.getNodeIdx(next)
        return step[3]

    def gausianNoise(self, seq, scale):
        seqG = []
        for t in seq:
            if t != -1:
                t += np.random.normal(0, scale)
            seqG.append(t)
        return seqG


    CDIT = 0
    CDAH = 1
    SYMBOLTREE = {
        '~': [  [1, 2], 99, 99], # 0
        'E': [  [3, 4], 0, CDIT], # 1
        'T': [  [38, 39], 0, CDAH], # 2
        'I': [  [5, 6], 1, CDIT], # 3
        'A': [  [21, 22], 1, CDAH], # 4
        'S': [  [7, 8], 3, CDIT], # 5
        'U': [  [14, 15], 3, CDAH], # 6
        'H': [  [9, 10], 5, CDIT], # 7
        'V': [  [11, 12], 5, CDAH], # 8
        '5': [  [0, 0], 7, CDIT], # 9
        '4': [  [0, 0], 7, CDAH], # 10
        '\x8A': [  [0, 0], 8, CDAH], # 11
        '3': [  [0, 0], 8, CDAH], # 12
        '$': [  [0, 0], 11, CDIT], # 13
        'F': [  [0, 0], 6, CDIT], # 14
        '\xDC': [  [17, 18], 6, CDAH], # 15
        '\xC9': [  [0, 0], 14, CDIT], # 16
        '\xD0': [  [19, 20], 15, CDIT], # 17
        '2': [  [0, 0], 15, CDAH], # 18
        '?': [  [0, 0], 17, CDIT], # 19
        '_': [  [0, 0], 17, CDAH], # 20
        'R': [  [23, 24], 4, CDIT], # 21
        'W': [  [30, 31], 4, CDAH], # 22
        'L': [  [25, 26], 21, CDIT], # 23
        'a': [  [28, 0], 21, CDAH], # 24
        '&': [  [0, 0], 23, CDIT], # 25
        'e': [  [27, 0], 23, CDAH], # 26
        '"': [  [0, 0], 26, CDIT], # 27
        '+': [  [0, 29], 24, CDIT], # 28
        '.': [  [0, 0], 28, CDAH], # 29
        'P': [  [32, 33], 22, CDIT], # 30
        'J': [  [35, 36], 22, CDAH], # 31
        'p': [  [0, 0], 30, CDIT], # 32
        'aa': [  [0, 0], 30, CDAH], # 33
        '@': [  [0, 0], 33, CDIT], # 34
        '\x86': [  [0, 0], 31, CDAH], # 35
        '1': [  [0, 0], 31, CDAH], # 36
        '\\':  [  [0, 0], 36, CDIT], # 37

        'N': [  [40, 41], 2, CDIT], # 38
        'M': [  [42, 43], 2, CDAH], # 39

        'D': [  [44, 45], 38, CDIT], # 40
        'K': [  [46, 47], 38, CDAH], # 41
        'G': [  [48, 49], 39, CDIT], # 42
        'O': [  [50, 51], 39, CDAH], # 43
        'B': [  [52, 53], 40, CDIT], # 44
        'X': [  [54, 0], 40, CDAH], # 45
        'C': [  [55, 0], 41, CDIT], # 46
        'Y': [  [56, 0], 41, CDAH], # 47
        'Z': [  [57, 0], 42, CDIT], # 48
        'Q': [  [58, 59], 42, CDAH], # 49

        '\xD6': [  [60, 0], 43, CDIT], # 50
        '\xD7': [  [61, 62], 43, CDAH], # 51
        '6': [  [0, 65], 44, CDIT], # 52
        '=': [  [0, 0], 44, CDAH], # 53
        '/': [  [0, 0], 45, CDIT], # 54
        '\xC7': [  [0, 0], 46, CDIT], # 55
        '(': [  [0, 64], 47, CDIT], # 56
        '7': [  [0, 0], 48, CDIT], # 57
        '\xee': [  [0, 0], 49, CDIT], # 58
        '\xD1': [  [0, 0], 49, CDAH], # 59
        '8': [  [63, 0], 50, CDIT], # 60
        '9': [  [0, 0], 51, CDIT], # 61
        '0': [  [0, 0], 51, CDAH], # 62
        ': ': [  [0, 0], 60, CDIT], # 63
        ')': [  [0, 0], 56, CDAH], # 64
        '-': [  [0, 0], 52, CDAH], # 65
    }
def test(char):
    CWdata = morseData()
    character = char
    print("Character = " + character)
    seq = CWdata.getMorseSeqFwd(character)
    print('CW = ', seq)

    decodeChar = CWdata.decodeMorseSeq(seq)
    print("decoded character = " + decodeChar)

    timingSeq = CWdata.generateTiming(character, 5, CWdata.lastMarkType.spaceWord)
    print(len(timingSeq), timingSeq)
    print('-\n')
"""
test('l')
test('9')
test('f')
test('k')
test('7')
test('3')
"""

alphaCharacters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890'
alphaList = list(alphaCharacters)
print(alphaList)
CWdata = morseData()
labels = []
label =0
x =[]
for alpha in alphaList:
    for wpm in [5,7,10,16,20]:
        for i in range(10):
            T= CWdata.generateTiming(alpha, wpm, CWdata.lastMarkType.spaceWord)
            labels.append(label)
            x.append(T)
    label += 1
    #print(alpha, x)
print('Sizeof(T) = ', len(T))

print(labels)


model = tf.keras.Sequential([
    tf.keras.layers.InputLayer(shape=[11]),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(len(alphaList))])


model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

Tx = tf.convert_to_tensor(x,dtype=tf.float32)
Ty = tf.convert_to_tensor(labels,dtype=tf.int32)
#print(Tx,Ty)

model.fit(Tx, Ty, epochs=5, verbose=1)

test = []
label_test = []
label = 0
for alpha in alphaList:
    #print('gen alpha = ', alpha)
    test.append(CWdata.gausianNoise(CWdata.generateTiming(alpha, 5, CWdata.lastMarkType.spaceWord), 10))
    label_test.append(label)
    label += 1
x_test = tf.convert_to_tensor(test, dtype=tf.float32)
y_test = tf.convert_to_tensor(label_test, dtype=tf.int32)

qtest = []
qtest.append(CWdata.generateTiming('Q', 5, CWdata.lastMarkType.spaceWord))
q_test = tf.convert_to_tensor(qtest)

qpred = model.predict(q_test)
"""
"""
ialpha = 0
for predlist in qpred:
    for pred in predlist:
        print('character = ',alphaList[ialpha], 'pred = ', pred)
        ialpha += 1
"""
"""


#print('len(Tx) = ', len(Tx))
#print(len(y_pred))
#print(x_test)
#print('y_pred = ', y_pred, " Char = ", alphaList[y_pred])
print('=========')
#print(x_test, y_test)
print('=========')

score = model.evaluate(x_test,y_test, verbose = 1)
print(score)

