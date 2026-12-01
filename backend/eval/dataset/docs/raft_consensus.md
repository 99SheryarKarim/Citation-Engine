# The Raft Consensus Algorithm: A Practitioner's Overview

Raft is a consensus algorithm for managing a replicated log. It was designed by Diego Ongaro and John Ousterhout at Stanford University and published in 2014 under the title "In Search of an Understandable Consensus Algorithm". Its primary design goal was understandability: the authors argued that Paxos, the dominant algorithm at the time, was notoriously difficult to teach and to implement correctly.

## Server States and Terms

At any given time each server is in one of three states: leader, follower, or candidate. In normal operation there is exactly one leader and all of the other servers are followers. Followers are passive: they issue no requests on their own but simply respond to requests from leaders and candidates.

Raft divides time into terms of arbitrary length. Terms are numbered with consecutive integers, and each term begins with an election. Terms act as a logical clock, allowing servers to detect obsolete information such as stale leaders. If a server receives a request with a stale term number, it rejects the request.

## Leader Election

Leaders send periodic heartbeats to all followers in order to maintain their authority. If a follower receives no communication over a period of time called the election timeout, it assumes there is no viable leader and begins an election. To begin an election, a follower increments its current term, transitions to candidate state, votes for itself, and requests votes from the other servers in parallel.

A candidate wins an election if it receives votes from a majority of the servers in the full cluster for the same term. Each server will vote for at most one candidate in a given term, on a first-come-first-served basis. The majority rule ensures that at most one candidate can win the election for a particular term.

Raft uses randomized election timeouts to ensure that split votes are rare and are resolved quickly. Election timeouts are chosen randomly from a fixed interval, for example 150 to 300 milliseconds. This spreads out the servers so that in most cases only a single server will time out first.

## Log Replication

Once a leader has been elected, it begins servicing client requests. Each client request contains a command to be executed by the replicated state machines. The leader appends the command to its log as a new entry, then issues AppendEntries RPCs in parallel to each of the other servers to replicate the entry.

A log entry is considered committed once the leader that created the entry has replicated it on a majority of the servers. Committed entries are durable and will eventually be executed by all of the available state machines. The leader keeps track of the highest index it knows to be committed and includes that index in future AppendEntries RPCs.

The Log Matching Property guarantees that if two entries in different logs have the same index and term, then they store the same command, and the logs are identical in all preceding entries.

## Safety

Raft restricts which servers may be elected leader. The election restriction ensures that the leader for any given term contains all of the entries committed in previous terms. A voter denies its vote if its own log is more up-to-date than that of the candidate. Raft determines which of two logs is more up-to-date by comparing the index and term of the last entries in the logs.

## Cluster Membership Changes

Changing the cluster configuration, such as replacing a failed machine, cannot be done atomically on all servers at once. Raft uses a two-phase approach called joint consensus, in which the cluster temporarily combines both the old and new configurations. Many production systems instead use single-server changes, adding or removing one server at a time.

## Log Compaction

The log grows during normal operation, so Raft uses snapshotting to discard obsolete information. Each server takes snapshots independently, covering only the committed entries in its log. When a follower lags too far behind, the leader sends it a snapshot using the InstallSnapshot RPC.

## Practical Deployment

Clusters typically contain five servers, which allows the system to tolerate two failures. A three-server cluster tolerates the failure of a single server. Well-known implementations include etcd, which backs Kubernetes, and HashiCorp Consul.
