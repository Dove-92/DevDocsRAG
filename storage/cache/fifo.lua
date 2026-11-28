-- 只操作本命名空间的问答 Key；写入、清理过期索引及 FIFO 淘汰一次完成。
local key, index = KEYS[1], KEYS[2]
local mode, raw = ARGV[1], ARGV[2]
local ttl, limit = tonumber(ARGV[3]), tonumber(ARGV[4])
local prefix = ARGV[5] .. ':'
local function owned(candidate)
    if string.sub(candidate, 1, #prefix) ~= prefix then return false end
    local suffix = string.sub(candidate, #prefix + 1)
    return #suffix == 129 and string.sub(suffix, 65, 65) == ':'
        and string.match(string.sub(suffix, 1, 64), '^[0-9a-f]+$')
        and string.match(string.sub(suffix, 66), '^[0-9a-f]+$')
end
if not owned(key) or index ~= prefix .. 'fifo' then
    return redis.error_reply('invalid qa cache namespace')
end
local index_type = redis.call('TYPE', index).ok
if index_type ~= 'none' and index_type ~= 'zset' then
    return redis.error_reply('invalid qa cache fifo type')
end
if not ttl or ttl <= 0 or ttl ~= math.floor(ttl) or limit ~= 50 then
    return redis.error_reply('invalid qa cache policy')
end
local clock = redis.call('TIME')
local now_us = tonumber(clock[1]) * 1000000 + tonumber(clock[2])
local now_ms = math.floor(now_us / 1000)
local payload = cjson.decode(raw)
local score, deadline
if mode == 'migrate' then
    if redis.call('GET', key) ~= raw then return {0, 'changed_or_missing'} end
    if redis.call('ZSCORE', index, key) then return {0, 'already_indexed'} end
    local remaining = redis.call('PTTL', key)
    if remaining <= 0 then return {0, 'no_confirmed_ttl'} end
    local created = tonumber(payload.created_at)
    local previous_ttl = tonumber(ARGV[6])
    if not created or not previous_ttl or previous_ttl <= 0 then return {0, 'unverified_time'} end
    -- 旧 SET EX 的真实写入毫秒由过期时间反推，并与 payload 秒级时间交叉检查。
    local written_ms = now_ms + remaining - previous_ttl * 1000
    if math.abs(written_ms - created * 1000) > 2000 or created * 1000 > now_ms then
        return {0, 'unverified_time'}
    end
    deadline = created * 1000 + ttl * 1000
    if deadline <= now_ms then return {0, 'too_old'} end
    score = written_ms * 1000
elseif mode == 'write' then
    score = now_us
    payload.created_at = tonumber(clock[1])
    payload.ttl_seconds = ttl
else
    return redis.error_reply('invalid qa cache operation')
end

for _, member in ipairs(redis.call('ZRANGE', index, 0, -1)) do
    -- 索引被意外放入外部 Key 时只移除索引项，绝不删除外部数据。
    if not owned(member) or redis.call('PTTL', member) <= 0 then
        redis.call('ZREM', index, member)
    end
end
if mode == 'write' then
    local latest = redis.call('ZREVRANGE', index, 0, 0, 'WITHSCORES')
    if #latest > 0 and score <= tonumber(latest[2]) then score = tonumber(latest[2]) + 1 end
    -- 字符串保留微秒整数精度；相同时以脚本写入顺序稳定递增。
    payload.written_at_us = string.format('%.0f', score)
    redis.call('SET', key, cjson.encode(payload), 'EX', ttl)
else
    -- 迁移保留答案原文，只改为“原始写入时间 + 7 天”的绝对截止时间。
    redis.call('PEXPIREAT', key, string.format('%.0f', deadline))
end
redis.call('ZADD', index, string.format('%.0f', score), key)
local overflow = redis.call('ZCARD', index) - limit
local evicted = 0
if overflow > 0 then
    for _, member in ipairs(redis.call('ZRANGE', index, 0, overflow - 1)) do
        if owned(member) then evicted = evicted + redis.call('DEL', member) end
        redis.call('ZREM', index, member)
    end
end
local max_ttl = 0
for _, member in ipairs(redis.call('ZRANGE', index, 0, -1)) do
    max_ttl = math.max(max_ttl, redis.call('PTTL', member))
end
if max_ttl > 0 then redis.call('PEXPIRE', index, max_ttl) else redis.call('DEL', index) end
return {1, evicted, string.format('%.0f', score)}
