# UMBP L1 master — design

The L1 pools of one `umbp_standalone_server` manage the HBM of that node. This
document adds a directory of those pools to the master, so that what every
server's pools hold is known in one place. Off by default
(`UMBP_L1_MASTER=1` on each server turns it on).

Read with [`design-master-control-plane.md`](design-master-control-plane.md)
(the master) and the "L1 pools over the store" section of
[`runtime-env-vars.md`](runtime-env-vars.md).

---

## 1. Problem

A server knows which keys its own pools hold. Across servers there are two
links only: `UMBP_L1_PEERS` (a server reads another server's HBM) and the DRAM
store (placed by the master). No server knows what another one holds. Four
things follow, each patched on its own so far.

1. **Blocks stored twice.** A pool writes a slot to the store when it holds
   the last copy of its key, and "last" looks at the pools of the same server
   (`PoolManager::LastCopyLocked`). With prefill and decode on different
   nodes, the prefill node pushes every prompt's KV to the decode node, then
   evicts its own copy and stores it, while the decode node's HBM still holds
   the block: about a third of the store's keys in the measured deployment.
   #1211 added `PeerHolds`: the writer ahead asks every peer about its
   candidates, remembers a "held" answer on the slot for 10 s
   (`UMBP_L1_PEER_LAST_COPY_TTL_MS`), asks again at half that age, and takes
   the answer back in five places (load and remove, the store's own drops, a
   cleared store, a `Clear` of the group, another store generation). The
   answer binds nobody: the peer may lose the block without writing it.
2. **Last copies lost unseen.** A key carries a `stored` mark; an eviction
   that finds it writes nothing. The store tells the pools what it drops
   (`LocalEvictionHooks`), but only on the node where the copy was. The master
   places a copy on any node, so a mark goes stale when another node evicts
   the copy; the last L1 copy is then evicted without a write and without
   being counted in `lost_slots`. Draft #1194 adds a recheck before such an
   eviction (`BatchRefresh`, peer RPC `RefreshKeys`, three switches).
3. **One call per peer.** `FetchPeers` probes the peers one after another for
   every window of keys, on the path of a request's first token; a key nobody
   holds costs a call to each. `PeerHolds` asks every peer as well.
4. **A store keeps what another node's pools hold.** A store that has to
   evict is named the blocks its own server's pools hold, to drop first
   (`UMBP_L1_STORE_EVICT_HELD`): they cost nothing to lose. What the pools of
   another server hold it does not know, and the copies are spread over all
   nodes, so most of what a decode server's pools hold a second time sits in
   the store of the prefill node, and stays there while blocks nobody else
   has are evicted.

## 2. Goals

- One place that knows which servers hold a key in L1.
- Problems 1 to 4 handled by that place, with less mechanism than today.
- A block in one place: in a pool while a pool uses it, in a store after.
- A decision for the coordination RPCs: `PeerHolds` (in `main`, default off)
  and `RefreshKeys` / `BatchRefresh` (draft #1194).
- Cost per key that does not grow with the number of servers.
- Nothing new on the path of a publish, an allocation or an eviction: one P
  pool evicts about 4,000 last copies a second.
- Nothing added that loses a block, or holds up a call, when the master is
  away.

Not goals: placing L1 content, moving it between servers, or the order in
which a store evicts what no pool holds.

## 3. Options considered

| Option | What it is | Why not |
|---|---|---|
| Keep the peer calls | `PeerHolds` + TTL + withdrawals, #1194's recheck | Every new case is one more withdrawal; the answer binds nobody; N calls per question; nothing reaches a server about a drop on another node. |
| Strongly consistent master | Every publish and eviction is a master transaction | A round trip in `Allocate` and `Apply`; the pools stop when the master does. The control plane's own design note rejects this for the store. |
| Every server keeps every other server's holdings | The master (or gossip) replicates all holdings to all servers; each decides alone | Traffic grows with servers × keys; two servers can still decide at once to rely on each other, so a tie-break is needed anyway. |
| The engine says where it pushed | The prefill engine tells its pool which decode node took the block | Exact for one case, but needs engine changes, says nothing once the decode node evicts, and does not touch problems 2 and 3. Can be added later as a hint. |
| Probe the peers side by side (problem 3 only) | `FetchPeers` calls every peer at once | The wait becomes the slowest peer's, but every fetch still costs every peer a call, a miss included. Independent of the directory; it could be added for the peers the directory does not answer for. |
| **A directory in the master, asked ahead of time** | Servers report holdings in an ordered stream; the master answers one question bindingly | Chosen: below. |

Where the directory lives:

| Place | Verdict |
|---|---|
| A new process | One more binary, address and failure to handle; it would not see the store's index, which problem 2 needs. |
| One of the servers | Roles differ per server; needs an election when it goes. |
| **The existing `umbp_master`** | It already knows every node, its liveness and the store's index; every server already has its address. One new class and three RPCs. |

The master's external-KV index (hash → node → tier, behind
`ReportExternalKvBlocks` / `RevokeExternalKvBlocks` / `MatchExternalKv`; the
former `ExternalKvBlockIndex`, now part of the metadata store) has the shape
of the lookup, and was the first candidate. It is not reused: it has no order between a report and a revoke
(separate unary calls), no per-holder state, nothing flows back to the
reporter, and its entries feed the external KV schedulers' matches and
counters. What is needed beyond a map is exactly what it lacks.

## 4. Design

```
   server A (umbp_standalone_server)            umbp_master                 server B
  ┌───────────────────────────────┐      ┌──────────────────────┐   ┌──────────────────┐
  │ PoolManager                   │      │ L1Directory          │   │ PoolManager      │
  │  key gained / gone ─► events ─┼─────►│  key ─► [B, A*]      │◄──┼─ events          │
  │  writer ahead ─────► asks ────┼─────►│   (* = left to B)    │   │                  │
  │  ◄── leave it / write it ─────┼──────┤                      │   │                  │
  │  ◄── taken back, store dropped┼──────┤                      │   │                  │
  │  FetchPeers ──► L1Locate ─────┼─────►│                      │   │                  │
  │  store evicts ► L1Duplicates ─┼─────►│                      │   │                  │
  └───────────────────────────────┘      │  ▲ block gone, new   │   └──────────────────┘
                                         │  block index (store) │
                                         └──────────────────────┘
        L1Sync, 5 to 50 ms apart                                       L1Sync
```

### 4.1 What the master keeps

`L1Directory` (`distributed/master/l1_directory.h`), owned by `MasterServer`:

- **Entries**: key space and key → the servers that hold the block in L1,
  each with four bits: *left* (the key was left to another server),
  *unheard* (a notice about the key is on its way to the server: it took the
  key back, the store dropped the block), *wrote* (the server was told to
  write the block and the store has not dropped it since) and *cold* (the
  server has asked about the key since it took the copy or last used it: the
  copy is among the next to go). With the second goes the number of
  the last notice sent, so that hearing an earlier one, or one about a copy
  the server has dropped since, is not taken for hearing the last. The
  key space is the one the pools write the block to the store under: it names
  the group, how its slots are cut and the store generation, so two servers
  meet in an entry exactly when a block one of them writes is the block the
  other reads, and the master can turn a store key into an entry.
- **Sessions**: one per server: its node id, the address of its L1 service,
  the servers it reads from (its `UMBP_L1_PEERS`), whether keys can be left
  to it, whether it has finished saying what it held and has had the answer
  to that, the sequence number it has reached, the entries it stands in (what
  ends its session goes through those, not through what every server holds),
  the notices waiting for it, the blocks its node's store may give up first
  (4.7), and when it last called. There is room for 4,096 servers at a time;
  the place of one that is gone is given to the next new one once all have
  been taken.

Nothing is persisted. A master that restarts starts empty and every server
sends what it holds again (4.3).

### 4.2 The rule

> **A server writes the last copy of a key it holds, unless the master has
> left the key to another server.**

Without the master, or before it has answered, every server writes its own
last copies: today's behaviour, and the fallback for every failure below.
Responsibility is the default; only the permission not to write is ever
granted, and only to the server that asked.

- **Ask.** The writer ahead already walks the coldest last copies of each
  pool (`UMBP_L1_DRAM_AHEAD`). With the master on, a last copy it has not
  asked about is not written: the key is queued as an ask, and the slot is
  passed over until the answer is in. Only a server that can do without
  writing asks: one that writes at eviction (while a slot is passed over, an
  eviction is its only write). Any other writes ahead as without the master,
  and still tells the master what it holds. A question also says that the
  copy is among the next to go, which the master has to know (4.7): so a
  server that reads from no peer, and is never left a key, asks as well, and
  so does any about a copy it need not write because the store has the block.
- **Grant.** The master leaves the key to the asker if another server holds
  it that (a) the asker reads from, (b) was not left the key itself, (c) has
  heard everything it was told about the key (that it took it back, that the
  store dropped the block: until then it may act on what it believed
  before), (d) has finished saying what its pools held when its session
  began and has had the answer to that (4.3: it is that answer which makes
  it forget what it believed stored before), (e) takes keys: it writes
  its own last copies at their eviction and its pools can be read by other
  servers, and (f) holds a copy it has not written: it has not itself been
  told that the key is its own, by an ask that was denied or by a take-back,
  or the store has dropped the block since, or the server has used its copy
  again since. A copy its server was told to write is in the store at the
  next pass of that server's writer, and from then on the asker's own offer
  is what the store answers: "already there". This is the rule `PeerHolds`
  has had since the review of
  #1211 (`WritesLastCopyLocked`: only a key the peer will still write
  itself). At the recipe's operating point the store builds with that rule
  score about half a point of prefix hit rate above the builds from before
  it; the first version of this directory left a key to any holder, written
  or not, as those earlier builds did. The asker itself must have no notice
  about the key still to hear.
  Its holding is then marked *left*, and stays so only while such a holder
  remains among the servers it reads from (take back, below). Otherwise the
  master denies, and the next pass of the
  writer writes the slot as before. A granted key is neither written ahead
  nor at its eviction, and the eviction asks nobody
  (`left_to_peer_evictions`, not in `lost_slots`). There is no TTL. A key is
  asked about once for each time its copy cools: again after an engine has
  used it, and after the store has dropped the block (below).
- **Used again.** An engine that takes a cached copy for a request, after the
  writer ahead had come to it, makes it a copy in use: what the master said
  of the key no longer stands, the key is this server's again, and the master
  hears it as a second `HOLD`. From then on others may rely on the copy, and
  a block of it in the store is one too many (4.7).
- **Take back.** For every server a key was left to, the master keeps a
  responsible holder among the servers it reads from, for as long as it
  holds the key. Responsible: not left the key itself, alive, a server that
  takes keys, and one that has had the answer to its account (4.3). When
  the last such holder goes (its copy evicted, its pool reopened, its server
  gone, or the key left to it in turn on the account of a server the first
  cannot read) the server is made responsible again and told so
  (`TAKEN_BACK`). Nobody else is left the key on its account from then on:
  not before it has the notice, when it would not write, and not after,
  when its copy is a written one (f). The key is then its own like any
  other: written ahead if it is in the writer's window, at its eviction
  otherwise; if the departing server did write the block, the store answers
  "already there" and nothing is copied. An answer that grants a key and
  takes it back at once (the holder went while the master was answering) is
  a take-back.
- **Locally, at once.** Two things a server sees before the master does:
  this node's own store dropping a copy (`StoreWillDrop`, `StoreDropped`),
  and this server's own load and remove freeing one. Another server that
  holds the block may count on that very copy (its mark says "stored") until
  it has heard. So from that moment the key is this server's: a grant is
  taken back on the spot, without the master, and the key is not asked
  about, whether it had been or not. Nor is it written ahead, nor an answer
  of the store that it has the block believed, before the master has told of
  the drop: until then its index may list the copy that went, and answer a
  write "already there". That holds when the session ends meanwhile, and
  when the key comes back from the server it had been left to.
- **And asked again.** The master hears of that drop with the node's next
  heartbeat and tells every server that holds the block (4.4), this one
  included. 200 ms after its notice the server asks again; the master leaves
  it the key if the other server has heard by then, and otherwise says
  "write it yourself". So a block that was loaded from the store and freed
  there (load and remove), or evicted by the store while two pools hold it,
  is left to the server whose copy stays longest, whether or not that server
  had written it before: it knows by then that the block is gone, and writes
  it again when its copy cools. A server that had written the block, and is
  told of the drop, asks again in the same way before it writes it once more:
  a server whose copy is in use may be the reason it was dropped. If no
  notice comes within 10 s (another node still has the block,
  say) the writer ahead stops waiting and writes the key as this server's
  own; an eviction never waits.
- **What a decode server generated.** The master also grants an ask when no
  other server has ever held the block and the asker does without such
  blocks (`UMBP_L1_DRAM_WRITE_GENERATED=0`, for decode servers). A prompt's
  blocks come to a decode server from the prefill server, which said that it
  holds them; what the decode server generates is its alone until a later
  request takes it from there. Only the master sees the difference. It goes
  by two things: whether another server has held the block at the same time,
  and whether a store has had it, since the prefill server may have written
  the block and let it go before the decode server has said that it holds
  it. Where a request does not carry on from what the last one generated
  (reasoning that is left out of the next prompt), none of these blocks is
  ever read: in a 300-session agent trace 14 of 6,573 requests read one,
  while they made up a tenth of a 4,400 GiB store after 15 minutes. If a
  request does, and comes before the copy has gone, the prefill server takes
  the block and it is one like any other. If it comes later, one answer is
  computed again. A block held since before its server's account was
  complete (4.3) counts as held by others: where it came from is not known.
  The master marks the key as left, so a server that has taken it is not
  left it in turn; when that server's copy goes, the first is made
  responsible as by any take-back.
- **How long a grant is believed.** Two seconds after the master's last
  answer. The server's client says the master is gone after as long, but an
  eviction reads the clock itself: a client that hangs in a call does not
  keep grants alive.

Grants for one key are decided under one lock in the master, so of two
servers that ask about each other's copy at the same moment one is granted
and one is denied. Any number of servers may run with the switch on; nothing
has to be configured "on one side only".

Everything else the master does is a notice or a hint.

### 4.3 One ordered stream per server

A server talks to the master through one unary RPC, `L1Sync`, called by one
thread: 50 ms apart while nothing happens, 5 ms apart while something does,
and at once while either side has more than one message carries. A call
carries what happened since the last one, in order, and returns the answers
and whatever the master has for this server:

| Direction | Content |
|---|---|
| request | runs of `HOLD` (this server has a copy of the key that another could read, one whose content has landed; or its copy was used again after the server had asked about it), `DROP` (it has none any more), `ASK`; its L1 address and its peers (read by the master when the session starts), whether it takes keys (a change ends the session); `complete` once everything it held has been said |
| reply | `granted` (one per asked key), runs of `TAKEN_BACK`, `STORE_DROPPING` (4.7) and `STORE_DROPPED`, `more`, `restart` |

- **Order.** Events are queued under the pool manager's lock as they happen
  and applied by the master in that order. The server numbers its
  questions and keeps the number with the key (it is not sent), so a grant
  is applied only to the copy it was asked about:
  one that has been evicted and republished since is a new copy with a
  question of its own, and the master's record of the old one is corrected
  by the `DROP` and `HOLD` that follow in the stream.
- **Sessions.** A request carries a session id and a sequence number. A
  repeated number gets the stored reply again; an older number of the same
  session (a copy of a call that was answered long ago) gets an empty reply
  and changes nothing; an unknown session or a gap gets `restart`. A new
  session starts from nothing: the master forgets what
  it had for the node (taking back whatever was left to others on its
  account), the server forgets every grant, drops what it had queued, and
  sends its holdings again, a slice of slots per call, with the events that
  happen meanwhile ahead of each slice. A key is said once per session, by
  the account or by the event of a new copy, whichever comes to a copy that
  can be read first. Questions wait until the account is done, and nobody is
  left a key on this server's account until it has had the answer to its
  last slice.
- **Marks.** When the master has answered the call that completed that
  account, the server forgets its `stored` marks: a store drop while the
  master did not know the server held the block was not told to anybody.
  The blocks are offered again as they cool (at once on a server that
  writes at publish, as after a `Clear`); the store answers "already there",
  without a copy, for what it still has. One thing outlives a session: a key
  taken back at a store drop on this node stays so until the master has told
  of that drop (4.2), in whatever session.
- **One way to recover.** A master restart, a lost call that cannot be
  repeated, a `Clear` (which moves a group to another key space), this
  node's store being cleared, and a pool that can no longer be written from
  or read by others, all start a new session. There is no second repair
  path.
- **Liveness.** A server that has had no reply for 2 s forgets its grants and
  writes everything until it has a session again; it only probes the master
  meanwhile, and queues nothing. The master drops a session that has not
  called for 5 s, as if every key of it had been dropped: it looks on a
  server's call, every 1.25 s at most, and from its reaper when no server
  calls any more. A server that
  stops says so (an empty new session), so its peers do not wait 5 s. Nor do
  they when its process ends: the master notices that within seconds, and the
  session ends with the node. A server that starts again is a new node, with a
  session of its own (`design-master-control-plane.md`).

Cost: an event is a key (the space is sent once per run), a batch at most
16,384 keys or 2 MiB. A server that publishes and evicts 10,000 keys a
second sends about 1 MB/s; an idle one sends 20 calls a second that carry
no key.

### 4.4 Store drops reach every holder (problem 2)

The master's index already hears of every copy a node's store loses: a
`REMOVE` on the node's heartbeat, a full sync that no longer names it, the
node unregistering or expiring. The index now tells an observer
(`IMasterMetadataStore::SetBlocksGoneObserver`) the keys that lost their
*last* location, after it has lost them, and gathers them only while some
server has a session with the directory. The directory turns each into its
entry and queues `STORE_DROPPED` for every server that holds the block in
L1; the server clears its mark, so the block is written again before its
last L1 copy goes. A server that was told counts for nobody's grant until
its next call, which says it has the notice. On the server a notice does
nothing else: it takes no grant back (the server the key was left to was
told with this one), it is not counted in the statistics of this node's own
store drops, and it leaves the account of a drop this node's store is still
reporting alone, except that a "kept" of that report is no longer believed.
For a key the server itself took back at this drop it is the signal to ask
again (4.2).

So the drop notice that used to stop at the node boundary is carried across
by the master: in any eviction mode, for a discard as for an eviction
(`UMBP_L1_DRAM_LOAD_REMOVE`), from a node whose server predates this change,
and key by key also when a node resynchronises or leaves. A copy that goes
while another node still has the block is no drop. The notice follows the
index, so the write that comes after it is routed, not answered "already
there" from the location that went.

How fast: the node queues the `REMOVE` when it drops, and its heartbeat goes
out after 128 queued events (`UMBP_AUTO_FLUSH_EVENT_THRESHOLD`) or at the
heartbeat interval (5 s by default), whichever is first; the server then
hears on its next call. Under load that is tens of milliseconds; the drop of
a store that is otherwise idle can take 5 s to arrive. The local hooks stay
as they are: a node's own drops reach its pools at once.

### 4.5 Finding a block (problem 3)

`L1Locate(space, keys)` returns the servers the master answers for, of those
the asker reads from, and, per key, which of them hold it. The master
answers for a server that is alive, has finished saying what it held, holds
nothing it cannot name (4.6), and has no key of the group under another
generation.

With the master on, every read asks it: `FetchPeers` calls it once for each
8,192 keys its own pools lack, and then reads window by window (as many keys
as the peer takes, up to 1,024) from the peer that holds the longest run of
them. That peer is not probed. It is asked for the whole window, not for the
run the master knows of, and `AcquireRead` answers with what it has: so a key
published there since its last call to the master (5 to 50 ms) comes along
with the rest. What the peer does not have is looked for at the next peer
that holds it by the master's word. A read costs one call to the master and,
per window, the read itself, whatever the number of servers; without the
master it is a probe of each peer in turn for every window, until one has the
window whole. A `probe_only` fetch is answered from the master's word alone.

What `AcquireRead` has to name (the peer's incarnation and its read epoch, of
60 s) a probe used to bring. It is remembered from the last probe of the
peer, with the number of keys it takes, so a peer is probed the first time it
is read from and once a minute after. A peer that refuses a read (it has
restarted, or its epoch has ended) is probed for that window, and the read
goes on. When one does not answer, the fetch goes on at another holder, and
it is probed before it is read from again: it holds up no more than it does
without the master.

Probed as before are: the peers the master does not answer for (no session
there, an older server, a session still being told, a peer that cleared), for
what the others do not hold; and every peer when the master cannot be asked
(200 ms deadline, then left alone for 5 s) and after a `Clear` of the asker's
group. One question is about 8,192 keys at most: a longer read asks again each
time it gets to the end of them. Peers are matched by the address they are
listed under in `UMBP_L1_PEERS`.

The directory is a hint in both directions. A holder that has gone since
costs a read that grants nothing. A key published since the peer's last call
is missed when it is the first of a window: such a read finds the block in the
store or not at all. In the runs of 2026-12-27 less than 1% of the requests of
a conversation came within 50 ms of the end of the last one, and what those
answers had generated was under 0.001% of all prompt tokens.

### 4.6 In the pool manager

| Where | Change |
|---|---|
| `Holders` (one per key) | `duty`: not asked, asking, mine, dropped here, told of that drop, left; the session it was set in, so that a new session invalidates every entry at once; the number of the question, while asking (the time of the drop or of the notice, in the two states after a drop here) |
| `Apply` / `FetchLocal` / `UnindexLocked` | a key's first copy whose content has landed queues `HOLD`, the last such copy that goes `DROP`. An engine publishes a block before its GPU has written it: that copy is said once a `Commit` has got past it, so nobody is left a key on the account of a copy that cannot be read yet, and may never be |
| `WriteAhead` | asks instead of writing a last copy not yet asked about, and about a stored one it has nothing to write for; passes over asking and left ones, and one dropped here or about to be dropped until the master has told of the drop (with a session or without, 10 s at most, and not before the master knows that the block is held here) and 200 ms more; writes the rest |
| `Apply` (an engine takes a cached copy) | a key asked about before becomes this server's again and is said to the master once more |
| `TakeFreeLocked` | a left last copy goes without a write, if the master was heard from within 2 s; one whose store copy is being dropped is passed over until the master has told of the drop (at most 10 s, at most 64 slots per eviction, and only while there is another slot to take) |
| `ReleaseToStore` | asks `MasterApi::Duplicates` first (4.7), without the lock; the walk of this server's own pools follows for what that leaves wanting |
| `StoreWillDrop`, `StoreDropped`, `RemoveWorker` | the key is this server's until the master has told of the drop: a grant is taken back locally, nothing is asked |
| `STORE_DROPPED` from the master | clears the mark; a key dropped here, or one this server was told to write, is asked about again 200 ms later |
| `STORE_DROPPING` from the master | clears the mark; the key is this server's and is not offered until `STORE_DROPPED` follows, nor is a key left to another server that comes back in between |
| `Clear`, `StoreCleared`, a pool quarantined, without the store or not FABRIC | new session |
| `FetchPeers` | asks `MasterApi::Locate` once and reads from the peers it names (4.5) |
| `Holds` (#1211, until removed) | answers "nothing held" with the master on |

`PoolManager::TakeMasterEvents`, `ApplyMasterReply` and `MasterLost` are the
calls the client thread makes; `MasterApi` is the two calls the pools make
(`Locate` on a fetch, `Duplicates` on an eviction of the store).
The client (`standalone/l1_master_client.h`) owns the channel and the thread
and nothing else. The asks ride in the stream, so the writer thread makes no
RPC and no pool is held busy for one. A publish and an eviction gain one
queued key under the lock they already hold.

A group whose pools are cut in more than one way (pools over different
numbers of allocations) has no one name for a key: it is left out, and
written as without the master. A server with such a group says so
(`unnamed`), and `L1Locate` does not answer for it; its other groups take
part as any.

### 4.7 What a store gives up first (problem 4)

A node's store that has to evict asks its server for blocks that cost
nothing to lose, before it goes by its own order (`ReleaseToStore`, today
the blocks the server's own pools hold). With the master on, the server asks
the master first: `L1Duplicates(node, max_keys)`. The master has both halves
of the answer, who holds a block in L1 and which nodes store it, and names
the blocks of that node's store that some server holds in L1 too, with a
copy that is in use there (not *cold*) and is that server's to write (not
*left*, takes keys, has finished its account). Such a server writes the block
again when its copy cools, so the store's copy is one too many until then.
A block whose holders have all asked about it is not named: its copy goes
soon, and was written for that.

- **Only while room is short.** What is named is written a second time when
  its copy cools, and that write makes the store drop one more block, which may
  be a named one again: with a full store the writes grow until every block
  that leaves a pool is written. That pays for a block that would go otherwise
  and is still in use, not for one nobody has asked for in a while. So a store
  asks for names only while its own coldest block has been used in the last
  fifteen minutes (`PeerPool::NamesPay`, `UMBP_L1_STORE_EVICT_HELD_WITHIN_MS`).
  The limit has to be longer than the pauses after which a session comes back.
  Measured with a 300-session agent trace whose pauses last up to five minutes,
  on 2,750 GiB of DRAM: 96.6 % of the prompts' tokens found with fifteen
  minutes, 94.4 % with five, 93.2 % without the master.
- **A store with an SSD below its memory.** While the SSD has room, the memory
  moves everything down in its own order and asks for no names: the move costs
  less than the second write. Once the SSD is full, and drops what has been
  used lately, what is named is dropped from the memory, not
  moved down: moved, it would take the SSD's room for a second copy, in front
  of blocks only the store has, and the SSD, which goes by when a block came to
  it, would later drop it as old although it had been in use all the time. The
  rest is moved down in the memory's own order. When the moves fall so far
  behind that the memory is all but full, it drops what is named whatever the
  SSD has: a drop frees at once. The SSD is named, when it has to make room,
  the duplicates it has itself (`ssd_keys` in the request; the directory keeps
  its notes for the two apart). The walk of the server's own pools is not used
  there: a pool does not know which medium a key is on. The two take turns on
  one thread, so a pass over either asks for names for 200 ms at most and goes
  by its own order from there. All this is for an SSD that lets go of one key at
  a time (`UMBP_SSD_LAYOUT=offset_allocator`). With the segment log, the
  default, a whole segment goes, the emptiest and coldest first: such an SSD is
  named nothing, and no key of it is the next to go, so the memory asks for
  names as soon as the SSD is full.
- **How it knows.** When a server says it holds a key, or has used it again,
  the directory looks up which nodes store the block, and whether in memory
  or on an SSD (`L1Directory::Options::stored_on`, the index's
  `LookupBlock`); when a node
  reports blocks its store has gained (`SetBlocksStoredObserver`), it looks
  up whether a pool holds them. A block with both is noted for the node, once
  it has been there for 5 s (`duplicate_after`: a store does not evict what
  was looked up or read a moment ago). The most recently noted is named
  first. At most 262,144 notes per node and medium; a note is only a reason to look: the
  block is checked again when it is named. What no event could note (the
  node's server had no session yet, or a holder had not finished its
  account: after a restart of the master, say) is found by going through the
  entries, 1,024 at a time under a lock and for 50 ms per call, when the notes
  run out and at most every 30 s.
- **Told first, then named.** The master first queues `STORE_DROPPING` for
  every server that holds the block, and names it only when all of them have
  called again after that. By then none counts it as stored, so none lets its
  copy go unwritten. The call waits for them, 100 ms at most (they call
  within 5 to 50 ms); what is not heard by then is named by the next call.
  What was told more than 5 s ago is told again first: a server waits 10 s for
  a drop it was told of, then offers the block again and counts it as stored.
  So is what a server has taken or used since, or holds in a new session: that
  one has not been told.
  Until the drop has been reported and `STORE_DROPPED` follows, the block is
  not offered either: the index still has it, and would answer a write
  "already there" without a copy.
- **Named and kept.** A store that keeps a named block after all (a reader
  has it) is named it again 5 s later. A block that was dropped and written
  again while a pool still uses it was written by a server that does not ask;
  it is not named again before a pool takes or uses it anew, or the two
  would undo each other for ever.
- **When the master does not answer.** 200 ms deadline, then left alone for a
  second (30 s if it does not know the call): the store is named what its own
  server's pools hold, as today. The master looks for blocks to name for
  50 ms at most.

So room is made when it is needed and only by as much, whichever server's
pool and whichever node's store it is. `UMBP_L1_DRAM_LOAD_REMOVE`, which
frees every block a fixed time after a pool has loaded it, does the same
eagerly for loaded blocks alone, at the price of writing each again; with the
master it is not needed.

What stays twice is what the writers ahead have written for their next
evictions (`UMBP_L1_DRAM_AHEAD`, a share of each pool). That share is a
setting: large enough for the evictions of a burst, and no larger.

## 5. What it replaces

| Today | With the master |
|---|---|
| `PeerHolds` RPC, one call per peer and window | an `ASK` in the stream, answered once |
| Answer remembered 10 s, asked again at 5 s | a grant, valid until taken back |
| Withdrawals: `StoreCleared`, `Clear`, an answer older than a withdrawal | a new session |
| Withdrawals: load and remove, `StoreWillDrop` / `StoreDropped` | kept, as a local take-back (one call each); asked again after the master's notice, where #1211 asked the peer again |
| `generation` parameter, `Holds` refusing another generation | the generation is part of the key space |
| "Set it on one side only", `store_shared` | the master grants a key to one server; a server that does not take keys counts for nothing |
| `WritesLastCopyLocked`: a peer answers only for a copy it will still write | the master leaves a key only on the account of a copy whose server has not been told to write it (4.2 f) |
| Only peers that are fetch sources are asked | the master counts only holders the asker reads from |
| The writer thread blocked on a peer, the pool busy (2 s per peer) | no call on the writer thread |
| #1194 `UMBP_L1_STORE_RECHECK*`, `BatchRefresh` for it | `STORE_DROPPED` notices |
| A probe of every peer per window | `L1Locate` once per read, then the read from the peer that holds the keys; a probe only of peers the master does not answer for |
| `UMBP_L1_STORE_EVICT_HELD`: a store is named what its own server's pools hold | `L1Duplicates`: what any server's pools hold, on any node |

**RPC decisions.**

- `PeerHolds` (#1211, in `main`): **removed**, with the options, the slot
  fields, the four statistics and their tests, once the end-to-end run with
  the master is at least as good. Until then both exist, and a deployment
  can still run `UMBP_L1_PEER_LAST_COPY` instead (with both switches set
  the master is used and `PeerHolds` is not). The RPC name and
  `PoolStats` fields 50 to 53 are reserved. A server that still calls it gets
  `UNIMPLEMENTED`, which #1211 reads as "holds nothing": it writes everything.
- `BatchRefresh` for the recheck (#1194, not merged): **not needed**. The
  recheck asks the store, before a last copy goes, whether a mark still
  holds, and trusts the answer for 10 s; the notice says so when it stops
  holding. That half of #1194 should not be merged.
- `RefreshKeys` and refresh-on-dedup (#1194's other half): **kept, outside
  this design**. A write answered "already there" from the master's index
  can be wrong while the index is behind a drop (one heartbeat), or names a
  node that has died and not yet expired (seconds; 30 s if the master cannot
  reach its peer service). When that write is the one
  an eviction makes, no L1 copy is left for a notice to reach. Asking the
  node that holds the copy, which is what `RefreshKeys` does, is the fix, and
  it also moves the copy to the recent end of that node's eviction order. It
  is a call inside the store, not between the L1 pools.
- `PeerProbe`, `AcquireRead`, `ReleaseRead`: data path, unchanged.

New: `L1Sync`, `L1Locate` and `L1Duplicates` on `UMBPMaster`; `PoolStats`
fields 54 to 57.

## 6. Failures

"Left to B" below: A was granted the key because B holds it.

| Event | What happens |
|---|---|
| B's engine reopens its pool, B detaches it | Every key of the pool queues `DROP`. For each key left to A the master takes the grant back; the key is A's own from then on, written ahead or when its copy goes. A copy A had already evicted is gone with B's: the price of not storing a block twice, bounded by what B held unwritten. |
| B clears a pool | The same, then B starts a new session in its new key space; nothing of B's counts for A any more. |
| B stops | It says so, and every grant on its account is taken back at once. |
| B crashes or hangs | B's session ends once the master has noticed that its process is gone, or after 5 s, and every grant made on its account is taken back. What A evicted in between, and before, is lost with B's HBM. |
| B's eviction cannot write (the store refuses) | B counts it in `lost_slots` as today and queues `DROP`; A's grant is taken back. A server that does not write at eviction at all (`UMBP_L1_DRAM_WRITE_AT_EVICTION=0`) does not take keys to begin with. |
| B skips a queued save (#1258 `drop_queued`) | As the line above (`dropped_queued_slots`). |
| A's own load and remove (#1192) frees the store copy B relied on | A takes the key back at once. The node that held the copy reports the `REMOVE`; the master tells both `STORE_DROPPED`; B's mark is cleared; A asks again 200 ms later. It is left the key if B has called since, and writes the block itself if not. |
| A's own node's store evicts a copy B relied on | The same, also while A has no session with the master: its next session does not ask about the key before the master's notice. |
| B needs slots between the naming of a block it holds to a store and the report of the drop | An eviction passes that block over while it can take another. If it cannot, B writes the block; if the index still has it, the write is answered "already there" and the block is gone: see 10. |
| A store is named a block B holds, and B crashes | The block goes with B's HBM: the same price as for a key left to B. |
| The store evicts a copy on a third node | The master tells every server that holds the key, after that node's heartbeat (4.4). Until then both marks stand: see 10. |
| `Clear` moves a group to another generation | Another key space, so other entries: nothing is shared with a server in another generation, by construction. The clearing server starts a new session. |
| A reads from servers that do not hold the key, or cannot read B | Not granted: A writes its last copy. |
| B's copy goes while a third server, which A does not read from, still holds the key and writes it | A takes the key back all the same: it is left a key only while a responsible holder is among the servers it reads from. |
| A lists B under an address B does not announce (`UMBP_L1_PEERS` against B's `UMBP_L1_PEER_ADDRESS`) | Nothing is ever left to A on B's account: A writes its own last copies (B may still be left keys on A's account, if it lists A as A announces itself). The master warns once per session of A that no server announces the address; a server that announces a wildcard address (`0.0.0.0`) warns at its start. |
| A is still saying what it holds (new session) | It asks nothing yet and writes its last copies. Nobody is left a key on A's account until A has said everything and has had the answer: until then A still believes the marks from before its session, and a drop while it had none was told to nobody. |
| Master restarts | Every server gets `restart`, forgets its grants, writes what it is responsible for (everything, at first), says again what it holds, and then forgets its marks. A grant from before the restart is acted on for at most 2 s. |
| Master unreachable, or hangs | After 2 s without an answer no grant is believed, and every last copy is written as without the switch. Fetches probe every peer. No call of an engine waits for the master: asks and events are queued (and dropped with the session), `Locate` has a 200 ms deadline and is then left alone for 5 s. Whether the store can take the write without the master is the store's matter, as today. |
| Old server, new master | It never opens a session: it counts for nobody, writes everything, and is probed by its peers as before. Its `PeerHolds` calls are answered "nothing held" by a server with the master on, and `UNIMPLEMENTED` once the RPC is removed. |
| New server, old master | `L1Sync` is `UNIMPLEMENTED`: the server logs it, stays without a session and behaves as without the switch; it asks again every 30 s. |

## 7. More servers

- An event goes to the master once, and a notice only to the servers that
  hold that key: messages per key grow with its holders (two, usually), not
  with the servers.
- An ask is one entry lookup, whatever the number of peers.
- The master's memory is one entry per key held in some HBM, a few bytes per
  holder; a session that ends scans it once.
- The master learns every server's L1 address and peers with its session.
  The static `UMBP_L1_PEERS` list is still what a server may read from;
  filling it from the master is the natural next step and needs no new
  state.
- A store is named duplicates of its own node's blocks only, noted as they
  come about: the cost of a call grows with what it returns, not with the
  number of servers or blocks.

## 8. Statistics

Per pool (`PoolStats` 54 to 57, and at the end of the `backing store pool=`
line while the switch is on): `master_asked_keys`, `left_to_peer_slots`
(grants), `left_to_peer_evictions` (last copies that went without a write on
a grant), `taken_back_slots` (grants withdrawn, by the master or locally).
The line ends in `unshared=` once a decode server has let go of blocks it
alone had (4.2; counted for the server, part of `left_to_peer`).
The master logs sessions as they start and end. A server logs how many
blocks of its node's store the master has named, every 8,192.

## 9. Tests

- `test_l1_directory`: the master's rule on its own: grant and deny, servers
  asking about each other at once, a holder the asker does not read from,
  take back on drop / session end / silence, a holder not counted once it
  was told the key is its own (by a denied ask or a take-back) until it
  holds the key anew, uses it again, or has heard that the store dropped the
  block, nor while it is still saying what it held, a server left a key that asks
  again or whose only readable holder goes, a server that does not take
  keys, more servers over time than there are places, the last server going
  silent, one that comes back under another address, repeated and missed calls,
  store drops, the size of a reply. What a store is named: blocks
  of its own node that any server holds, the most recently taken first, after
  5 s, once, when every holder has heard and not before, a holder that is gone
  not waited for; not a block whose holders have all asked about it, left it,
  gone or do not take keys; one written while another server uses it; one used
  again; one the store kept, again; one written again after its drop, not;
  one told of and not named, once it is a duplicate again; one told of long
  ago, or taken since, after its holders were told again; one that was there
  before the node's server had a session, found a slice of the entries per
  call; the end of a session against a plain account of who holds what.
- `test_l1_master`: several pool managers, one store and a directory in one
  process, the test handing the batches over: a key another server holds is
  neither written ahead nor at eviction and is written once by the other; a
  denied key is written; the grant is taken back on reopen, detach, `Clear`
  and a failed eviction write; an answer for a copy since evicted; grant and
  take-back in one answer; a grant not believed after 2 s of silence; a
  drop on this node and a load and remove (taken back, not asked about nor
  written ahead until the master has told of it, also when the key comes back
  or the session ends meanwhile, asked again after, written here if it never
  does, the block written again by the server it is left to, and put back
  here while that server has not heard); a key
  the other server has already written, offered here too; a copy used again,
  asked about again; a store named what another server's pool holds, that
  block written again once it cools, also when the store's own report is
  late, and not offered before that report, nor evicted while there is another
  slot; a copy loaded from the store, not
  named once it has cooled; without the master's answer, what this server's
  pools hold; a new session; drops before and during it, and a write on its
  way when it starts; a drop on another node; a key that comes back between the
  naming of its block and the drop; nothing written ahead that the master does
  not know is held; a block still being written, said
  once it has landed and nobody left the key before, also when it is all that
  is left of the key; slots an engine reserves ahead of a forward (#1258), and
  the save of one it gives up.
- `test_l1_master_rpc`: over gRPC against a `MasterServer`: the same rule,
  a server that stops, and what its pools do from then on, a peer listed
  twice, a master that restarts, one that hangs, one that does
  not know the RPC, and the store's side through real heartbeats: a `REMOVE`,
  one of two copies, a full sync, a node that leaves, a key taken back
  at a drop here that is left again after the heartbeat, and a store named
  what another server's pool holds of the blocks its node has reported.
- Random runs (in `test_l1_master`, 40 seeds): two or three servers
  publish, load, use again, evict and lose their session, also with a reply
  on its way; some blocks land some steps after they were published; the store drops blocks on a
  node whose server holds them, the master hearing some steps later (a write
  ahead is answered "already there" until then, and stores nothing), on
  nodes that hold none of them, and as it is named them; the clock moves; the narrow orders are
  forced on purpose. After every step, a block that a pool held or the store
  was given is in a pool or in the store, unless the store dropped it while
  no pool had it. Every fifth seed runs without the master. Other seeds than
  these forty: `L1M_RANDOM_FROM=<n>`. Worth running by the ten thousand after
  a change here: of the ways to lose a block that it found while this was
  written, the rarest showed once in 100,000.
- Threads (in `test_l1_directory`): servers that take, use, ask about and
  drop keys, nodes that report what their stores gain and stores that ask
  what to drop and drop it, all at once; the directory ends with what the
  servers hold.
- Checked while writing this: each of 136 small changes that break one of
  the above (55 in the pool manager, 60 in the directory, 7 in the client, 6
  in the index, 8 in the wiring) makes at least one of these tests fail.

## 10. Known limits

- **What is left to B is in B's HBM only.** If B loses it without writing —
  a crash, a reopen, a detach, a write the store refuses, `drop_queued` — and
  A's copy is already gone, the block is gone. A hears within two calls
  (about 10 to 100 ms; 5 s for a server that died), so the loss is what A
  evicted in that time plus what it had evicted before. `lost_slots` on B
  counts what B knew it lost; nothing counts a crash.
- **A block named to a store can still be lost in one way:** every pool that
  uses it lets its copy go before the drop has been reported to the master.
  The write at that eviction is answered from the index, which still has the
  block. Tens of milliseconds under load, for a copy that was in use when the
  block was named; an eviction takes such a slot only when it finds no other
  (the first 64 it meets are passed over). Nor does a server that had left
  the block to another wait for the report if its own copy is used again, or
  its session ends, before the report comes: it may write the block too early,
  and loses it if that copy is evicted before the notice. A copy just used is
  the last a pool evicts, and a pool turns over in ten seconds or more.
- **A drop on a third node arrives with that node's heartbeat**: tens of
  milliseconds under load, up to 5 s on an idle store. Until then a server
  that stored the block still believes its mark, and a server the key was
  left to still relies on it. Before this change the notice never arrived.
- **A copy that goes before the master knows who holds the block.** A
  notice reaches the servers the directory names at that moment. What a
  server writes ahead is covered: it writes only what the master knows it
  holds. A block it has just loaded from the store (`Fetch` into slots the
  pool picks) counts as stored from the load on, and the master hears of the
  load 5 to 50 ms later: dropped in between, it keeps its mark (at most 2 s
  if the server's calls are held up: after that it starts a new session,
  which forgets every mark). What stands against it today: an eviction by
  recency takes a copy that was just used last; a node keeps what was just
  looked up on it for the lookup lease (`UMBP_LOOKUP_LEASE_MS`, 5 s);
  another server's load and remove waits 3 s before it frees a copy
  (`UMBP_L1_DRAM_LOAD_REMOVE_DELAY_MS`). Not excluded: either of the two set
  under 2 s, or a store that evicts in another order.
- **Asking again after a drop here rests on two waits.** 200 ms after the
  master's notice the other server has as a rule called again; if it has
  not, the asker is told to write the block itself, which costs a copy and
  loses nothing. And a notice of an *earlier* drop of the same key that is
  still on its way when this node's store drops the block again is taken for
  the later one: for that a copy must be written and dropped within one call
  interval.
- **A metadata store that does not report what it loses** (the observer is
  optional in `IMasterMetadataStore`; the in-memory store, the only one in
  the tree, implements it) would send no notices: marks would not be cleared
  for a drop on another node, as before this change, and a key taken back
  at a drop here would stay this server's.
- **A master keeps 65,536 key spaces for as long as it runs** (a `Clear` of
  a group makes one). Past that it says so once and keeps no key of a new
  space: its servers write everything, as without the switch.
- **A write answered "already there" from an index that is behind** is
  waited for only where this server knows of the drop: one on its own node,
  or one the master has announced (4.2). A block that comes to it just as a
  store drops it is marked as stored until the master's notice, tens of
  milliseconds later under load, and lost if it is evicted within that time
  (see `RefreshKeys` in 5). What was loaded is leased for longer than that.
- **A new session costs a pass over every entry** when its marks are
  forgotten, and one offer per stored block afterwards. Sessions restart on
  a `Clear` of any group, on a master restart and after 2 s without the
  master, not in steady state.
- **Reads through the master have not been measured yet.** With one peer the
  calls saved are the probes of a read's windows after the first; what it
  saves with several needs a deployment that has them.
