import math

# def calculate_distance(vector, codeword):
#     total = 0
#     for i in range(len(vector)):
#         difference = vector[i] - codeword[i]
#         total = total + difference * difference

#     return total


# def find_nearest_index(vector, codebook):
#     best_index = 0
#     best_distance = calculate_distance(vector, codebook[0])

#     for index in range(1, len(codebook)):
#         distance = calculate_distance(vector, codebook[index])
#         if distance < best_distance:
#             best_distance = distance
#             best_index = index

#     return best_index


# def find_all_indices(vectors, codebook):
#     indices = []
#     for vector in vectors:
#         index = find_nearest_index(vector, codebook)
#         indices.append(index)
#     return indices


def calculate_bits_per_index(k):
    bits = max(1, math.ceil(math.log2(k)))
    return bits


def index_to_bits(index, bits_per_index):
    binary = format(index, 'b')
    return binary.zfill(bits_per_index)


def indices_to_bits(indices, bits_per_index):
    all_bits = ''
    for index in indices:
        all_bits = all_bits + index_to_bits(index, bits_per_index)
    return all_bits



def add_padding(bit_string):
    padding_count = (8 - (len(bit_string) % 8)) % 8
    padded_bits = bit_string + '0' * padding_count
    return padded_bits, padding_count


def bits_to_bytes(bit_string):
    padded_bits, padding_count = add_padding(bit_string)

    byte_values = []
    for start in range(0, len(padded_bits), 8):
        chunk = padded_bits[start:start + 8]
        byte_values.append(int(chunk, 2))

    return bytes(byte_values), padding_count



def clean_value(value):
    if value < 0:
        value = 0
    if value > 255:
        value = 255
    return value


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
            codeword.append(float(text))
        codebook.append(codeword)

    return codebook, block_h, block_w


def number_to_bytes(number, size):
    return number.to_bytes(size, 'big')


def bytes_to_number(data):
    return int.from_bytes(data, 'big')


def calculate_index_count(orig_h, orig_w, block_h, block_w):
    blocks_down = math.ceil(orig_h / block_h)
    blocks_across = math.ceil(orig_w / block_w)

    return blocks_down * blocks_across


# def calculate_padding_count(index_count, bits_per_index):
#     total_bits = index_count * bits_per_index
#     padded_count = (8 - (total_bits % 8)) % 8
#     return padded_count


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
