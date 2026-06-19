from typing import List, Union
from ep_mpd.eg_psi.type1.client import ClientType1
from ep_mpd.eg_psi.utils import keygen_pairwise_type1
from ep_mpd.eg_psi.type1.tp import SemiTrustedThirdPartyType1
from ep_mpd.eg_psi.utils import EgPsiType, EgPsiDataType
import time
from collections import defaultdict
from datetime import datetime


class MultiPartyDeduplicator:

    def __init__(self, client_data: List, data_type: EgPsiDataType, eg_type: EgPsiType = EgPsiType.TYPE1,
                 debug: bool = False):
        self.eg_type = eg_type
        self.data_type = data_type
        self.client_data = client_data  # List of all client's datasets
        self.clients = {}  # stores all clients. key is client id
        self.client_ids = []  # stores client ids
        self.tp = SemiTrustedThirdPartyType1()
        self.num_clients = 0
        self.debug = debug

        self.type1_encryptions = defaultdict(list)  # format: (level, (group0 time, group1 time))
        self.type1_receive_tp = defaultdict(list)  # format: (level, (group0 time, group1 time))
        self.type1_send_tp = defaultdict(list)  # format: (level, group0 send time)
        self.type1_receive_group_0 = defaultdict(list)  # format: (level, group0 receive time)

        self.time_start = None
        self.time_end = None

        self.time_start = datetime.now()

        self.init_clients()

    def init_clients(self):

        self.num_clients = len(self.client_data)

        # Create all keys
        for client_id in range(self.num_clients):
            self.client_ids.append(client_id)

        keys = keygen_pairwise_type1(client_ids=self.client_ids)

        # Create all clients
        for client_id, data in zip(self.client_ids, self.client_data):
            client = ClientType1(client_id=client_id, data_type=self.data_type)
            client.set_keys(keys=keys[client_id])
            client.create_set(data_set=data)
            self.clients[client_id] = client

    def eg_psi_type1(self, left, mid, right, level):
        
        if self.debug:
            print("\n\nGroup 0 IDs: ", self.client_ids[left:mid])
            print("Group 1 IDs: ", self.client_ids[mid:right])
            print("Level: ", level)

        group_0_encryptions = []
        group_1_encryptions = []
        group_0_receive_tp = []
        group_1_receive_tp = []
        group_0_receive = []
        group_0_send_tp = []

        # Create group 1 and send to TTP
        for client_id in self.client_ids[mid:right]:
            client = self.clients[client_id]
            client.set_group(1)

            start = time.perf_counter()
            client.encrypt_elements(other_client_ids=self.client_ids[left:mid])
            end = time.perf_counter()
            group_1_encryptions.append((client_id, end - start))

            start = time.perf_counter()
            self.tp.receive_from_client(client_group=1, client_id=client_id, client_data=client.s_prime)
            end = time.perf_counter()
            group_1_receive_tp.append((client_id, end - start))
            client.reset_client()

            if self.debug:
                print("Before -> Group 1, Client Id: {}, Client Data: {}".format(client_id, client.s))

        # Create group 0 and send to TTP
        for client_id in self.client_ids[left:mid]:
            client = self.clients[client_id]
            client.set_group(0)

            start = time.perf_counter()
            client.encrypt_elements(other_client_ids=self.client_ids[mid:right])
            end = time.perf_counter()
            group_0_encryptions.append((client_id, end - start))

            start = time.perf_counter()
            self.tp.receive_from_client(client_group=0, client_id=client_id, client_data=client.s_prime)
            end = time.perf_counter()
            group_0_receive_tp.append((client_id, end - start))

            if self.debug:
                print("Before -> Group 0, Client Id: {}, Client Data: {}".format(client_id, client.s))

            start = time.perf_counter()
            r = self.tp.send_to_client(client_group=0, client_id=client_id, client_data=client.s_prime)
            end = time.perf_counter()
            group_0_send_tp.append((client_id, end - start))

            start = time.perf_counter()
            client.set_intersection(r)
            end = time.perf_counter()
            group_0_receive.append((client_id, end - start))

            if self.debug:
                print("After -> Group 0, Client Id: {}, Client Data: {}".format(client_id, client.s))

        # Clients in group 1 only reset and do no compute intersection
        for client_id in self.client_ids[mid:right]:
            client = self.clients[client_id]
            client.reset_client()
            if self.debug:
                print("After -> Group 1, Client Id: {}, Client Data: {}".format(client_id, client.s))

        self.type1_encryptions[level].append((group_0_encryptions, group_1_encryptions))
        self.type1_receive_tp[level].append((group_0_receive_tp, group_1_receive_tp))
        self.type1_send_tp[level].append(group_0_send_tp)
        self.type1_receive_group_0[level].append(group_0_receive)

        # Clean up for next round. Clients automatically clean up after intersection
        self.tp.clear_all()

    def deduplicate(self):

        # Recurse down the tree and run eg_psi on groups
        def mpd(left, right, level):
            # base case, trivially intersection free
            if right == left + 1:
                return
            mid = (left + right) // 2
            if self.debug:
                print("Level: ", level)
                print("Indices Left: ", self.client_ids[left:mid])
                print("Indices Right: ", self.client_ids[mid:right])
                print()
            mpd(left, mid, level + 1)
            mpd(mid, right, level + 1)
            self.eg_psi_type1(left, mid, right, level)

        mpd(0, self.num_clients, 0)
        self.time_end = datetime.now()

    def get_combined_dataset(self) -> List[Union[int, str]]:

        combined_dataset = []

        for client_id in self.clients:
            combined_dataset += self.clients[client_id].get_deduplicated_dataset()

        return combined_dataset

    def get_client_dataset(self, client_id: int) -> List[Union[int, str]]:
        return self.clients[client_id].get_deduplicated_dataset()

    def print_timing_stats(self):

        total_time = 0
        levels = list(self.type1_encryptions.keys())
        levels.sort()

        for level in levels[::-1]:
            print("\nCurrent Level: ", level)
            print("\nClient Encryptions and TP Receive\n")
            client_encryptions = self.type1_encryptions[level]
            tp_receive = self.type1_receive_tp[level]
            tp_send = self.type1_send_tp[level]
            client_dedup = self.type1_receive_group_0[level]

            level_time = 0
            encrypt_receive_time = 0
            for ((group_0_encryptions, group_1_encryptions), (group_0_receive, group_1_receive)) in zip(
                    client_encryptions, tp_receive):

                print("\nGroup 0 clients")
                for data_encrypt, data_receive in zip(group_0_encryptions, group_0_receive):
                    assert data_receive[0] == data_encrypt[0]
                    print(
                        "\nClient: {}, Client Encrypt Time: {}".format(data_encrypt[0], round(data_encrypt[1], 5)))
                    print("Client: {}, TP Receive Time: {}".format(data_receive[0], round(data_receive[1], 5)))
                    encrypt_receive_time = max(data_receive[1] + data_encrypt[1], encrypt_receive_time)

                print("\nGroup 1 clients")
                for data_encrypt, data_receive in zip(group_1_encryptions, group_1_receive):
                    assert data_receive[0] == data_encrypt[0]
                    print(
                        "\nClient: {}, Client Encrypt Time: {}".format(data_encrypt[0], round(data_encrypt[1], 5)))
                    print("Client: {}, TP Receive Time: {}".format(data_receive[0], round(data_receive[1], 5)))
                    encrypt_receive_time = max(data_receive[1] + data_encrypt[1], encrypt_receive_time)

            level_time += encrypt_receive_time
            print("\nClient Deduplicate and TP Send\n")

            tp_accum_time = 0
            effective_client_times = []
            for (group_0_send_tp, group_0_receive_tp) in zip(tp_send, client_dedup):

                for data_send, data_receive in zip(group_0_send_tp, group_0_receive_tp):
                    assert data_send[0] == data_receive[0]
                    print("\nClient: {}, TP Send Time: {}".format(data_send[0], round(data_send[1], 5)))
                    print("Client: {}, Client Deduplicate Time: {}".format(data_receive[0],
                                                                           round(data_receive[1], 5)))
                    effective_client_times.append(tp_accum_time + data_send[1] + data_receive[1])
                    tp_accum_time += data_send[1]

            send_deduplicate_time = max(effective_client_times)
            level_time += send_deduplicate_time
            print("\nLevel: {}, Time for entire level: {}".format(level, round(level_time, 5)))
            total_time += level_time

        print("\n\nTotal time for entire protocol: {}".format(round(total_time, 5)))

        print("\nWall clock time\nStart time: ", self.time_start)
        print("End time: ", self.time_end)
