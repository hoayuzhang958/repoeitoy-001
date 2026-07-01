import torch
import numpy as np
from matplotlib import pyplot as plt
#from statsmodels.sandbox.distributions.examples.matchdist import targetdist
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision import datasets
import torch.nn.functional as F

batch_size = 64
learning_rate = 0.001
EPOCH = 5


torch.manual_seed(20240713)
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

train_dataset = datasets.MNIST(root='./data/mnist', train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root='./data/mnist', train=False, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

fig = plt.figure()
for i in range(12):
    plt.subplot(3, 4, i+1)
    plt.tight_layout()
    plt.imshow(train_dataset.train_data[i], cmap='gray', interpolation='none')
    plt.title("Labels: {}".format(train_dataset.train_labels[i]))
    plt.xticks([])
    plt.yticks([])
plt.show()


class Net(torch.nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # 第一层卷积
        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv2d(1, 10, kernel_size=5),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
        )
        # 第二层卷积
        self.conv2 = torch.nn.Sequential(
            torch.nn.Conv2d(10, 20, kernel_size=5),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
        )
        # fc全连接层
        self.fc = torch.nn.Sequential(
        #     输入通道
        # 10（上一层输出通道），输出
        # 20
        # 个特征图
        # Conv：\(12 - 5 + 1=8\) → [b, 20, 8, 8]
        # Pool：\(8 / 2=4\) → 最终卷积输出：[batch, 20, 4, 4]
        # \(20×4×4 = \boldsymbol{320}\) → 正好对应后面全连接Linear(320, 50)
            torch.nn.Linear(320, 50),
            torch.nn.Linear(50, 10),
        )

    def forward(self, x):
        batch_size = x.size(0)#获取一个批次图片的数量
        x = self.conv1(x)# 过第一层卷积
        x = self.conv2(x) # 过第二层卷积
        ''' Complete the code below '''
        x = x.view(batch_size, -1)
        x = self.fc(x)
        return x


model = Net()
criterion = torch.nn.CrossEntropyLoss()
momentum = 0.5
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)


def train(epoch):
    running_loss = 0.0
    running_total = 0
    running_correct = 0
    for batch_idx, data in enumerate(train_loader, 0):
        inputs, target = data
        optimizer.zero_grad()# 清空上一轮梯度

        outputs = model(inputs)# 模型前向推理，输出[batch,10]各类别分数
        loss = criterion(outputs, target)# 计算预测和真实标签的损失

        loss.backward()# 反向传播，自动求梯度
        optimizer.step()# 优化器根据梯度更新网络权重

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, dim=1)# dim=1在10个类别里取最大值下标→预测标签
        running_total += inputs.shape[0] # 累加本批次样本数量
        ''' Complete the code below '''
        running_correct += (predicted== target).sum().item()

        if (batch_idx + 1) % 300 == 0:
            print('| Epoch %d | batch %5d / %d | loss: %.3f | acc: %.2f %% |'
                  % (epoch + 1, batch_idx + 1, len(train_loader), running_loss / 300, 100 * running_correct / running_total))
            running_loss = 0.0
            running_total = 0
            running_correct = 0


def test():
    correct = 0
    total = 0
    with torch.no_grad():
        for data in test_loader:
            images, labels = data
            outputs = model(images)
            _, predicted = torch.max(outputs.data, dim=1)
            total += labels.size(0)
            ''' Complete the code below '''
            correct += (predicted==labels).sum().item()
    acc = correct / total
    print('| Epoch %d / %d | Accuracy on test set: %.1f %% |' % (epoch+1, EPOCH, 100 * acc))
    return acc


if __name__ == '__main__':
    acc_list_test = []
    for epoch in range(EPOCH):
        train(epoch)
        acc_test = test()
        acc_list_test.append(acc_test)

    plt.plot(acc_list_test)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy On TestSet')
    plt.show()
