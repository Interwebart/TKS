import { createClient } from '@supabase/supabase-js'

const supabaseUrl = 'https://tkhlaxubhjlpxnhjakef.supabase.co'
const supabaseAnonKey = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InRraGxheHViaGpscHhuaGpha2VmIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzQzNjEyNjgsImV4cCI6MjA4OTkzNzI2OH0.XXtzekqjw-1eEAbRKMxhwboAvmnbyZkDmRKh60UKTc4'

export const supabase = createClient(supabaseUrl, supabaseAnonKey)
