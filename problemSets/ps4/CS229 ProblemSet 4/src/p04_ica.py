import numpy as np
import scipy.io.wavfile
import os
import numpy as np

def update_W(W, x, learning_rate):
    """
    Perform a gradient ascent update on W using data element x and the provided learning rate.

    This function should return the updated W.

    Use the laplace distribiution in this problem.

    Args:
        W: The W matrix for ICA (d, d)
        x: A single data element
        learning_rate: The learning rate to use

    Returns:
        The updated W
    """
    pass
    # *** START CODE HERE ***
    # grad = np.inverse(W.T - np.sign(W * x) x.T)
    # W = W + learning_rate * grad
    # # *** END CODE HERE ***
    #
    # return updated_W


def unmix(X, W):
    """
    Unmix an X matrix according to W using ICA.

    Args:
        X: The data matrix
        W: The W for ICA

    Returns:
        A numpy array S containing the split data
    """

    S = np.zeros(X.shape)


    # *** START CODE HERE ***
    # *** END CODE HERE ***

    return S

# Sample Rate: 指的是每秒钟从连续的声波中提取并记录多少个样本点
Fs = 11025

def normalize(dat):
    print(np.max(np.abs(dat)))
    return 0.99 * dat / np.max(np.abs(dat))

def load_data():
    mix = np.loadtxt('../data/mix.dat')
    return mix

def save_W(W):
    np.savetxt('output/W.txt',W)

def save_sound(audio, name):
    scipy.io.wavfile.write('output/{}.wav'.format(name), Fs, audio)

def save_sound_for_play(audio, name):
    """
    将音频数据保存为可播放的 .wav 文件
    """
    # 关键步骤：将范围在 [-1, 1] 的浮点数数组转换为 16-bit 整数数组
    # np.iinfo(np.int16).max 的值就是 32767
    audio_int = np.int16(audio * np.iinfo(np.int16).max)

    # 使用转换后的整数数组来写入文件
    scipy.io.wavfile.write('output/{}.wav'.format(name), Fs, audio_int)
    print(f"已成功保存文件: output/{name}.wav")

def unmixer(X):
    M, N = X.shape
    W = np.eye(N)

    anneal = [0.1 , 0.1, 0.1, 0.05, 0.05, 0.05, 0.02, 0.02, 0.01 , 0.01, 0.005, 0.005, 0.002, 0.002, 0.001, 0.001]
    print('Separating tracks ...')
    for lr in anneal:
        print(lr)
        rand = np.random.permutation(range(M))
        for i in rand:
            x = X[i]
            W = update_W(W, x, lr)

    return W

def main():
    # Seed the randomness of the simulation so this outputs the same thing each time
    np.random.seed(0)
    X = normalize(load_data())

    # print(np.max(X)) 音频数据被从 int16 压缩到 float [-1., 1.], 会无法直接播放

    print(X.shape)
    # print(f"Calculated duration: {X.shape[0] / Fs:.4f} seconds")
    # Calculated duration: 4.8473 seconds
    # 换算到剪辑软件是 4:25帧, 一帧1/30s, 共计 25/30=0.833s

    for i in range(X.shape[1]):
        save_sound(X[:, i], 'mixed_{}'.format(i))
        save_sound_for_play(X[:, i], 'mixed_for_play{}'.format(i))

    W = unmixer(X)
    print(W)
    save_W(W)

    # S = normalize(unmix(X, W))
    # assert S.shape[1] == 5
    # for i in range(S.shape[1]):
    #     if os.path.exists('split_{}'.format(i)):
    #         os.unlink('split_{}'.format(i))
    #     save_sound(S[:, i], 'split_{}'.format(i))

if __name__ == '__main__':
    main()
