import math

def calculate_distance(vector, codeword, metric):
    total = 0
    for i in range(len(vector)):
        difference = vector[i] - codeword[i]
        if metric == 'manhattan':
            total = total + abs(difference)
        else:
            total = total + difference * difference
    return total


def find_nearest_index(vector, codebook, metric):
    best_index = 0
    best_distance = calculate_distance(vector, codebook[0], metric)

    for index in range(1, len(codebook)):
        distance = calculate_distance(vector, codebook[index], metric)
        if distance < best_distance:
            best_distance = distance
            best_index = index

    return best_index


def find_all_indices(vectors, codebook, metric):
    indices = []
    for vector in vectors:
        index = find_nearest_index(vector, codebook, metric)
        indices.append(index)
    return indices


def calculate_bits_per_index(k): #////////////////////////////////////////////////// math
    bits = 1
    while 2 ** bits < k:
        bits = bits + 1
    return bits


def index_to_bits(index, bits_per_index):
    binary = format(index, 'b')
    return binary.zfill(bits_per_index)


def indices_to_bits(indices, bits_per_index):
    all_bits = ''
    for index in indices:
        all_bits = all_bits + index_to_bits(index, bits_per_index)
    return all_bits



def add_padding(bit_string): # ///////////////////////////////////// equation
    leftover = len(bit_string) % 8
    if leftover == 0:
        padding_count = 0
    else:
        padding_count = 8 - leftover
    padded_bits = bit_string + '0' * padding_count
    return padded_bits, padding_count


def bits_to_bytes(bit_string):
    padded_bits, padding_count = add_padding(bit_string)

    byte_values = []
    for start in range(0, len(padded_bits), 8):
        chunk = padded_bits[start:start + 8]
        byte_values.append(int(chunk, 2))

    return bytes(byte_values), padding_count



def clean_value(value): # //////////////////////////////// why
    number = int(value + 0.5)   # round to the nearest whole number
    if number < 0:
        number = 0
    if number > 255:
        number = 255
    return number


def save_codebook(codebook, block_h, block_w, file_name):
    file = open(file_name, 'w')

    file.write(str(len(codebook)) + ' ' + str(block_h) + ' ' + str(block_w) + '\n')

    for codeword in codebook:
        line = ''
        for value in codeword:
            line = line + str(clean_value(value)) + ' '
        file.write(line.strip() + '\n')

    file.close()


def load_codebook(file_name):
    file = open(file_name, 'r')
    lines = file.readlines()
    file.close()

    first_line = lines[0].split()
    k = int(first_line[0])
    block_h = int(first_line[1])
    block_w = int(first_line[2])

    codebook = []
    for i in range(1, k + 1):
        codeword = []
        for text in lines[i].split():
            codeword.append(int(text))
        codebook.append(codeword)

    return codebook, block_h, block_w


def number_to_bytes(number, size):
    return number.to_bytes(size, 'big')


def bytes_to_number(data):
    return int.from_bytes(data, 'big')


def calculate_index_count(orig_h, orig_w, block_h, block_w):
    blocks_down = (orig_h + block_h - 1) // block_h
    blocks_across = (orig_w + block_w - 1) // block_w
    return blocks_down * blocks_across


def calculate_padding_count(index_count, bits_per_index):
    total_bits = index_count * bits_per_index
    leftover = total_bits % 8
    if leftover == 0:
        return 0
    return 8 - leftover


def save_bin_file(file_name, byte_data, orig_h, orig_w):
    file = open(file_name, 'wb')
    file.write(number_to_bytes(orig_h, 2))
    file.write(number_to_bytes(orig_w, 2))
    file.write(byte_data)
    file.close()


def load_bin_file(file_name):
    file = open(file_name, 'rb')
    data = file.read()
    file.close()

    orig_h = bytes_to_number(data[0:2])
    orig_w = bytes_to_number(data[2:4])
    byte_data = data[4:]
    return orig_h, orig_w, byte_data


def bytes_to_indices(byte_data, bits_per_index, index_count):
    bit_string = ''
    for value in byte_data:
        bit_string = bit_string + format(value, '08b')

    indices = []
    for i in range(index_count):
        start = i * bits_per_index
        chunk = bit_string[start:start + bits_per_index]
        indices.append(int(chunk, 2))

    return indices



# if __name__ == '__main__':
#     codebook = [
#         [2, 3, 4, 5],
#         [8, 9, 7, 7],
#         [4, 10, 11, 11],
#         [16, 15, 19, 18],
#     ]

#     vectors = [
#         [1, 2, 3, 4],
#         [7, 9, 6, 6],
#         [4, 11, 12, 12],
#         [4, 9, 10, 10],
#         [15, 14, 20, 18],
#         [9, 9, 8, 8],
#         [4, 3, 4, 5],
#         [17, 16, 18, 18],
#         [1, 4, 5, 6],
#     ]

#     # Encoder side
#     indices = find_all_indices(vectors, codebook, 'manhattan')
#     print('indices:', indices)

#     bits_per_index = calculate_bits_per_index(len(codebook))
#     print('bits per index:', bits_per_index)

#     bit_string = indices_to_bits(indices, bits_per_index)
#     print('bit string:', bit_string)
#     print('total bits:', len(bit_string))

#     byte_data, padding_count = bits_to_bytes(bit_string)
#     print('padding bits:', padding_count)
#     print('bytes as numbers:', list(byte_data))
#     print('number of bytes:', len(byte_data))

#     save_codebook(codebook, 2, 2, 'codebook.txt')
#     save_bin_file('compressed.bin', byte_data, 6, 6)

#     # Decoder side: everything is rebuilt from the two files
#     loaded_codebook, block_h, block_w = load_codebook('codebook.txt')
#     orig_h, orig_w, loaded_bytes = load_bin_file('compressed.bin')

#     print('loaded codebook:', loaded_codebook)
#     print('block shape:', block_h, 'x', block_w)
#     print('same codebook:', loaded_codebook == codebook)

#     bits_per_index = calculate_bits_per_index(len(loaded_codebook))
#     index_count = calculate_index_count(orig_h, orig_w, block_h, block_w)
#     print('image size:', orig_h, 'x', orig_w)
#     print('calculated index count:', index_count)
#     print('calculated padding bits:', calculate_padding_count(index_count, bits_per_index))

#     loaded_indices = bytes_to_indices(loaded_bytes, bits_per_index, index_count)
#     print('loaded indices:', loaded_indices)
#     print('same indices:', loaded_indices == indices)
