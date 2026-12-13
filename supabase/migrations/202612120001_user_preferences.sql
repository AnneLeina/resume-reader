create table if not exists public.user_preferences (
    user_id uuid primary key references auth.users (id) on delete cascade,
    required_terms text not null default '' check (char_length(required_terms) <= 2000),
    text_representation text not null default 'TF-IDF vectors'
        check (text_representation in ('TF-IDF vectors', 'Sentence embeddings')),
    updated_at timestamptz not null default now()
);

alter table public.user_preferences enable row level security;

revoke all on public.user_preferences from anon;
grant select, insert, update on public.user_preferences to authenticated;

create policy "Users can read their own preferences"
on public.user_preferences
for select
to authenticated
using ((select auth.uid()) = user_id);

create policy "Users can create their own preferences"
on public.user_preferences
for insert
to authenticated
with check ((select auth.uid()) = user_id);

create policy "Users can update their own preferences"
on public.user_preferences
for update
to authenticated
using ((select auth.uid()) = user_id)
with check ((select auth.uid()) = user_id);
